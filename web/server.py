# -*- coding: utf-8 -*-
"""M7 零依赖网页服务。

## 为什么不用 Flask

README 第 9 节与交接文档都写明：本机 Python 3.13.5 为交付基线，界面只允许
标准库。多一个框架就多一条安装失败的路径，教师机不一定有网。

## 为什么必须自己写 multipart 解析

Python 3.13 已把标准库 `cgi` 整块移除（实测 importlib.util.find_spec('cgi')
返回 None），`cgi.FieldStorage` 这条老路走不通。因此这里按 RFC 7578 的最小
子集自己解析：按 boundary 切分、取每段的 Content-Disposition 里的 name 与
filename、正文去掉结尾 CRLF。只用得到「两个图片字段」，不需要解析嵌套
multipart，实现可以很短。

## 并发模型

ThreadingHTTPServer 每个请求一个线程，但真正的 GPU 推理在 pipeline 里
用全局锁串行化，避免多标签页同时提交时显存交错分配。HTTP 层因此不必自己排队。
"""

from __future__ import annotations

import json
import os
import signal
import socket
import sys
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common
from web import pipeline


STATIC_DIR = os.path.join(HERE, "static")

# 静态文件的 Content-Type。只服务本目录内三种文件，
# 不做通用目录遍历——通用实现对「路径穿越」要求更严，而这里根本用不上。
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

# 只接受的字段名。前端固定这两个名字，改名会同时在 app.js 里改。
FIELD_POSTURE = "posture"
FIELD_DROPPING = "dropping"


# ---------------------------------------------------------------- multipart


class FormPart(object):
    """一段 multipart 内容。filename 为空说明是普通表单值。"""

    __slots__ = ("name", "filename", "data", "content_type")

    def __init__(self, name, filename, data, content_type):
        """初始化一段表单内容。

        参数 name 为字段名，filename 为上传文件名（普通表单值为空），
        data 为去掉分隔符后的正文，content_type 为请求头中的类型（缺失为空串）。
        """
        self.name = name
        self.filename = filename
        self.data = data
        self.content_type = content_type


def parse_multipart(body: bytes, boundary: bytes) -> list:
    """把 multipart/form-data 的正文切成若干段。

    实现要点（每一条都对着一个真实的失败模式）：
      - boundary 前后的 `--` 必须一起匹配，否则正文里恰好出现同样的字符
        会被误切；
      - 每段结尾的 CRLF 属于分隔符不属于内容，必须剥掉，否则解码出的图片
        尾部多两个字节，imdecode 会直接返回 None；
      - 找不到头尾分隔符时返回空列表而不是抛异常，由调用方给出中文提示。
    """
    if not body or not boundary:
        return []

    delimiter = b"--" + boundary
    parts = []

    # 首段之前的内容是 preamble，按规范忽略
    segments = body.split(delimiter)
    for seg in segments[1:]:
        # 结束标记是整个分隔符后紧跟 "--"
        if seg.startswith(b"--"):
            break
        # 去掉紧跟分隔符的 CRLF
        if seg.startswith(b"\r\n"):
            seg = seg[2:]
        elif seg.startswith(b"\n"):
            seg = seg[1:]
        # 段尾的 CRLF 属分隔符，去掉
        if seg.endswith(b"\r\n"):
            seg = seg[:-2]
        elif seg.endswith(b"\n"):
            seg = seg[:-1]

        # 头与正文以空行分隔，优先 CRLFCRLF，兼容只发 LF 的客户端。
        head_end = seg.find(b"\r\n\r\n")
        sep_len = 4
        if head_end < 0:
            head_end = seg.find(b"\n\n")
            sep_len = 2
        if head_end < 0:
            continue

        head = seg[:head_end].decode("utf-8", "replace")
        data = seg[head_end + sep_len:]

        # 逐行解析头部属性；属性名大小写不敏感。
        name, filename, ctype = None, "", ""
        for line in head.splitlines():
            low = line.lower()
            if low.startswith("content-disposition:"):
                name = _attr(line, "name") or None
                filename = _attr(line, "filename") or ""
            elif low.startswith("content-type:"):
                ctype = line.split(":", 1)[1].strip()
        # 没有 name 的段丢弃：表单收集依赖字段名。
        if name:
            parts.append(FormPart(name, filename, data, ctype))
    return parts


def _attr(line: str, key: str) -> str:
    """从 Content-Disposition 里取一个属性的值，支持带引号与不带引号两种。"""
    marker = key + "="
    low = line.lower()
    i = low.find(marker)
    if i < 0:
        return ""
    rest = line[i + len(marker):]
    # 带引号的值取成对双引号之间的内容；缺少闭引号时取到行尾。
    if rest.startswith('"'):
        end = rest.find('"', 1)
        return rest[1:end] if end > 0 else rest[1:]
    # 不带引号时到分号或行尾为止
    out = []
    for ch in rest:
        if ch in ";,":
            break
        out.append(ch)
    return "".join(out).strip()


def boundary_of(content_type: str) -> bytes:
    """从 Content-Type 里抽出 boundary。缺失时返回空字节串。"""
    if not content_type:
        return b""
    val = _attr(content_type, "boundary")
    # Content-Type 头是 latin-1 文本，boundary 按 latin-1 编码即可还原字节。
    return val.encode("latin-1") if val else b""


# ---------------------------------------------------------------- 预检


def preflight() -> list:
    """启动前检查判定基准与权重是否齐备，返回问题列表。

    这一步的必要性来自一次实际情况：结果 JSON 由 run.py 生成，若使用者
    直接开网页而从没跑过完整流程，M1 的参考分布就不存在，判定无从谈起。
    与其等到用户传完图才报错，不如启动时就说明白「先双击 start.bat」。
    """
    problems = []

    # 先检查两份判定基准文件是否存在，再由 load_reference 验证内容有效。
    for name, path in (("M1 结果", "m1_result.json"),
                       ("M4 结果", "m4_result.json")):
        p = os.path.join(C.OUTPUT_DIR, path)
        if not os.path.exists(p):
            problems.append(
                "缺少 outputs/{0}（{1}）。请先在项目根目录双击 start.bat "
                "跑一次完整流程，生成结果文件后再打开网页。".format(path, name))

    # 复用 pipeline 的加载逻辑：阈值无效或文件损坏也会进入问题列表。
    try:
        pipeline.load_reference()
    except Exception as exc:
        problems.append(str(exc))

    # 权重缺失只警告、不阻断：对应通道会不可用，结论随之降级。
    weights = [
        ("M3 分割权重", C.M3_WEIGHTS),
        ("M4 自编码器权重", C.M4_WEIGHTS),
        ("M5 粪便分类器权重", C.M5_WEIGHTS),
    ]
    for name, p in weights:
        if not os.path.exists(p):
            problems.append(
                "缺少 {0}：{1}。缺失时对应通道会降级或不可用，"
                "结论可能降为「建议观察」。".format(name, p))

    return problems


# ---------------------------------------------------------------- 请求处理


class Handler(BaseHTTPRequestHandler):
    """网页请求处理器：分发路由、解析上传、调用判定并写出 JSON 响应。"""
    server_version = "ParrotLens/1.0"
    protocol_version = "HTTP/1.1"

    # 关掉 BaseHTTPRequestHandler 默认打到 stderr 的逐条访问日志。
    # 教师演示时终端要留给模块输出，一堆 GET /static/app.js 会淹没提示。
    def log_message(self, fmt, *args):
        """按环境变量决定是否输出访问日志，默认保持终端干净。"""
        if os.environ.get("PARROTLENS_WEB_VERBOSE"):
            sys.stderr.write("[web] " + (fmt % args) + "\n")

    # ------------------------------------------------------------ 分发

    def do_GET(self):
        """处理 GET 路由：页面入口、健康检查、favicon 与静态资源。"""
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send_file(os.path.join(STATIC_DIR, "index.html"))
        if path == "/api/health":
            return self._send_health()
        # 浏览器会自动请求 favicon；回空 204，避免无意义的 404 日志。
        if path == "/favicon.ico":
            return self._send_bytes(b"", "image/x-icon", HTTPStatus.NO_CONTENT)
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            # 只允许本目录下的普通文件名，拒绝任何带 ../ 或分隔符的路径
            if "/" in rel or "\\" in rel or rel.startswith("."):
                return self._send_json({"error": "非法的静态资源路径"},
                                       HTTPStatus.BAD_REQUEST)
            return self._send_file(os.path.join(STATIC_DIR, rel))
        # 未匹配的路径统一返回 JSON 404，并带上 path 便于排查。
        return self._send_json({"error": "未找到该地址", "path": path},
                               HTTPStatus.NOT_FOUND)

    def do_POST(self):
        """处理 POST 路由；目前只有 /api/analyze。"""
        path = urlparse(self.path).path
        if path != "/api/analyze":
            return self._send_json({"error": "未找到该地址", "path": path},
                                   HTTPStatus.NOT_FOUND)
        try:
            self._handle_analyze()
        # 未捕获异常在这里兜底：完整 traceback 写入 outputs/error_web.txt，响应只回摘要。
        except Exception as exc:
            detail = traceback.format_exc()
            common.write_text(os.path.join(C.OUTPUT_DIR, "error_web.txt"), detail)
            # 500 响应同样使用 ok=False + refuse 结构，前端可直接走拒绝渲染。
            self._send_json({
                "ok": False,
                "refuse": {"code": "server_error",
                           "message": "服务内部出错：{0}: {1}".format(
                               type(exc).__name__, exc)},
            }, HTTPStatus.INTERNAL_SERVER_ERROR)

    # ------------------------------------------------------------ 判定

    def _handle_analyze(self):
        """解析并校验 /api/analyze 的 multipart 表单，转交 pipeline 判定并返回 JSON。"""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self._send_json({
                "ok": False,
                "refuse": {"code": "empty_body", "message": "请求正文为空。"},
            }, HTTPStatus.BAD_REQUEST)

        # 正文大小先按 Content-Length 上限判断，超限时不再读入内存。
        limit = C.WEB_MAX_UPLOAD_MB * 1024 * 1024
        if length > limit:
            return self._send_json({
                "ok": False,
                "refuse": {"code": "too_large",
                           "message": "上传内容超过 {0} MB 限制，请先压缩图片再提交。"
                                      .format(C.WEB_MAX_UPLOAD_MB)},
            }, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

        # 完整正文读入内存；后续 multipart 解析不依赖磁盘临时文件。
        body = self._read_body(length)
        ctype = self.headers.get("Content-Type", "")

        # 校验 Content-Type 与 boundary，确认是页面提交的表单上传。
        if "multipart/form-data" not in ctype.lower():
            return self._send_json({
                "ok": False,
                "refuse": {"code": "bad_content_type",
                           "message": "请求不是表单上传，请通过页面提交图片。"},
            }, HTTPStatus.BAD_REQUEST)

        boundary = boundary_of(ctype)
        if not boundary:
            return self._send_json({
                "ok": False,
                "refuse": {"code": "no_boundary",
                           "message": "表单缺少分隔边界，上传未成功，请重试。"},
            }, HTTPStatus.BAD_REQUEST)

        # 按 boundary 切段；找不到头尾分隔符时返回空列表，后续按缺图处理。
        parts = parse_multipart(body, boundary)

        # 多张上传：浏览器多选文件时，会把多张图放进**同一个字段名**，
        # 形成多个同名 part。因此这里必须按字段名收集成列表，
        # 不能像单张时那样用 gets[p.name] = p 覆盖式赋值——
        # 那样只会留下最后一张，前面的全丢，而且不报错。
        # 只收集两个约定字段且正文非空的段，其余段忽略。
        got = {FIELD_POSTURE: [], FIELD_DROPPING: []}
        for p in parts:
            if p.name in got and p.data:
                got[p.name].append(p)

        # V9 的硬闸门：两类图片都必须提交。缺任一类直接拒绝，不进入判定。
        # 这条不是「建议」而是「强制」，理由见交接文档第七节：
        # 只给体态图会漏掉粪便证据，只给粪便图无法定位部位。
        missing = []
        if not got[FIELD_POSTURE]:
            missing.append("体态照片（鹦鹉全身或半身照）")
        if not got[FIELD_DROPPING]:
            missing.append("粪便照片（排泄物近照）")
        if missing:
            return self._send_json({
                "ok": False,
                "refuse": {
                    "code": "missing_images",
                    "message": "缺少必需的照片：{0}。请补拍或补选后重新提交。"
                               .format("、".join(missing)),
                    "missing": missing,
                },
            }, HTTPStatus.BAD_REQUEST)

        posts = got[FIELD_POSTURE]
        drops = got[FIELD_DROPPING]

        # 张数上限。超出部分截断而不是整体拒绝：用户一次误选整目录时，
        # 拒绝重来比「按上限处理并明确告知」更麻烦。截断信息通过
        # notice 字段回传，前端会在结果页顶部显示。
        notice = []
        if len(posts) > C.WEB_MAX_POSTURE:
            notice.append("体态照片传了 {0} 张，超过上限 {1} 张，已取前 {1} 张。"
                          .format(len(posts), C.WEB_MAX_POSTURE))
            posts = posts[:C.WEB_MAX_POSTURE]
        if len(drops) > C.WEB_MAX_DROPPING:
            notice.append("粪便照片传了 {0} 张，超过上限 {1} 张，已取前 {1} 张。"
                          .format(len(drops), C.WEB_MAX_DROPPING))
            drops = drops[:C.WEB_MAX_DROPPING]

        # 逐张校验扩展名。任何一张格式不对就整体拒绝，并指出是哪个文件：
        # 部分接受会让用户看到「提交成功」却少判了几张，比直接报错更难察觉。
        for group, label in ((posts, "体态照片"), (drops, "粪便照片")):
            for p in group:
                suffix = os.path.splitext(p.filename or "")[1].lower()
                if suffix not in C.WEB_ALLOWED_EXTS:
                    return self._send_json({
                        "ok": False,
                        "refuse": {
                            "code": "bad_ext",
                            "message": "{0}「{1}」的格式不受支持，只接受 {2}。".format(
                                label, p.filename or "未命名",
                                "、".join(C.WEB_ALLOWED_EXTS)),
                        },
                    }, HTTPStatus.BAD_REQUEST)

        # 组装成 pipeline 需要的三元组列表：(bytes, suffix, filename)。
        # filename 只是为了让结果页能说清「这条对应你选的哪张图」。
        post_items = [
            (p.data, os.path.splitext(p.filename or "")[1].lower(), p.filename or "")
            for p in posts
        ]
        drop_items = [
            (p.data, os.path.splitext(p.filename or "")[1].lower(), p.filename or "")
            for p in drops
        ]

        # 判定口径完全在 pipeline 内；HTTP 层只负责校验与组装结果。
        result = pipeline.analyze(post_items, drop_items)
        if notice:
            # 把截断提示带回结果页，放在最前面，避免被结论淹掉
            result["notice"] = notice
        # 判定被拒绝也是业务结果（ok=False），HTTP 状态仍为 200，由前端按 ok 区分。
        self._send_json(result, HTTPStatus.OK)

    def _read_body(self, length: int) -> bytes:
        """按 Content-Length 分块读完。"""
        # 单次最多读 64 KiB，读完 Content-Length 指定的字节数或遇到流结束。
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 65536))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    # ------------------------------------------------------------ 健康检查

    def _send_health(self):
        """返回服务信息与各模型是否就绪；只读缓存，不触发加载。"""
        info = {
            "ok": True,
            "service": "ParrotLens M7",
            "python": sys.version.split()[0],
            "host": C.WEB_HOST,
            "port": C.WEB_PORT,
            # warm 是启动时 warmup 的结果；未预热时为空对象。
            "warm": pipeline._CACHE.get("warm_info", {}),
        }
        # 模型状态只读 _CACHE；M2 的状态在 warm 字段里。
        for key, name in (("m3", "M3 分割权重"),
                          ("m4", "M4 自编码器权重"),
                          ("m5", "M5 粪便分类器权重")):
            info.setdefault("models", {})[key] = pipeline._CACHE.get(key) is not None
        self._send_json(info, HTTPStatus.OK)

    # ------------------------------------------------------------ 输出

    def _send_json(self, obj, status=HTTPStatus.OK):
        """把对象序列化为 UTF-8 JSON 并发送，保留中文。"""
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(data, "application/json; charset=utf-8", status)

    def _send_bytes(self, data: bytes, ctype: str, status=HTTPStatus.OK):
        """发送完整响应；统一不缓存，避免换图后显示旧结论。"""
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # 结果含图像数据，不能缓存，否则用户换图后看到旧结论
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _send_file(self, path: str):
        """读取静态文件并按扩展名选择 Content-Type 后发送。"""
        if not os.path.isfile(path):
            return self._send_json({"error": "文件不存在：{0}".format(
                os.path.basename(path))}, HTTPStatus.NOT_FOUND)
        ext = os.path.splitext(path)[1].lower()
        ctype = MIME.get(ext, "application/octet-stream")
        try:
            with open(path, "rb") as fh:
                data = fh.read()
        except OSError:
            return self._send_json({"error": "读取静态文件失败"},
                                   HTTPStatus.INTERNAL_SERVER_ERROR)
        self._send_bytes(data, ctype, HTTPStatus.OK)


# ---------------------------------------------------------------- 入口


def main(argv=None) -> int:
    """启动服务。返回进程退出码，供 run.py --web 直接透传。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    port = C.WEB_PORT
    host = C.WEB_HOST
    open_browser = False

    # 只认 --port 与内部开关 --open-browser，其余参数的解析归 run.py
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                print("[错误] --port 需要一个整数端口号，收到：{0}".format(argv[i + 1]))
                return 2
        elif a.startswith("--port="):
            try:
                port = int(a.split("=", 1)[1])
            except ValueError:
                print("[错误] --port 的值不是整数：{0}".format(a))
                return 2
        elif a == "--open-browser":
            # 内部开关，只由 start_web.bat 传入。
            #
            # 为什么用独立开关而不是「--web 就开浏览器」：用户明确要求
            # 「只有双击 start_web.bat 才开浏览器」，命令行
            # start.bat --web / run.py --web 保持原样、不开浏览器。
            # 这样命令行下调试时不会被突然弹出的窗口打断，
            # 而双击入口能给不熟悉命令行的使用者省掉手动输入网址这一步。
            open_browser = True

    print("=" * 60)
    print("  ParrotLens 网页界面 · M7")
    print("  《智能图像处理》期末考核")
    print("=" * 60)

    # 1. 清理上一轮的上传临时文件
    n_clean = pipeline.cleanup_staging()
    if n_clean:
        print("[信息] 已清理上一轮上传的临时文件 {0} 个".format(n_clean))

    # 2. 预检：结果 JSON 与权重。缺结果文件属于致命问题，直接退出并说明。
    problems = preflight()
    # 只有缺少 outputs/ 才是致命问题；权重缺失只警告，服务仍可启动。
    fatal = [p for p in problems if "缺少 outputs/" in p]
    for p in problems:
        print("[警告] {0}".format(p))
    if fatal:
        print("")
        print("[错误] 判定基准缺失，网页无法给出有依据的结论。")
        print("       请先关闭本窗口，双击项目根目录的 start.bat 跑一次完整流程。")
        print("       按任意键关闭...")
        try:
            input()
        except EOFError:
            pass
        return 1

    # 3. 预热模型，把首次请求的等待挪到这里
    print("[信息] 正在预热模型，请稍候...")
    info = pipeline.warmup(verbose=True)
    # 预热结果存进缓存，GET /api/health 会原样带回。
    pipeline._CACHE["warm_info"] = info
    if not info.get("torch"):
        print("[警告] torch 不可用，深度模块将降级或缺失。")

    # 4. 端口占用检查。规则要求给出中文提示，不得静默失败或强占端口。
    if _is_port_busy(host, port):
        print("")
        print("[错误] 端口 {0} 已被占用，网页服务无法启动。".format(port))
        print("       可能是上一次的窗口还没关，或别的程序占用了该端口。")
        print("       处理办法：关闭占用该端口的程序，或换一个端口启动：")
        print("           start.bat --web --port 8766")
        print("")
        print("按任意键关闭...")
        try:
            input()
        except EOFError:
            pass
        return 1

    # 5. 起服务
    try:
        # 绑定端口失败由 OSError 捕获；此时给出中文提示并返回非零退出码。
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        print("[错误] 无法监听 {0}:{1}：{2}".format(host, port, exc))
        return 1

    # 工作线程设为 daemon，主线程退出时不必等待空闲连接结束。
    httpd.daemon_threads = True

    print("")
    print("=" * 60)
    print("  服务已启动")
    print("  请在浏览器打开：http://{0}:{1}".format(host, port))
    print("  停止服务：在本窗口按 Ctrl+C")
    print("=" * 60)
    print("")

    # 自动打开浏览器。只在 start_web.bat 传入 --open-browser 时执行，
    # 命令行 --web 不会触发。
    #
    # 位置放在监听成功之后：此时端口已经 bind 住，浏览器一打开就能连上，
    # 不会出现「刷新一下才出来」的空白页。
    # 失败只提示、不影响服务——无桌面环境（如远程会话、纯命令行服务器）
    # 下 webbrowser.open 可能返回 False 或抛异常，此时用户仍可手动输入网址。
    if open_browser:
        _open_browser("http://{0}:{1}".format(host, port))

    def _shutdown(signum, frame):
        """信号处理回调：提示用户并请求关闭服务。"""
        print("\n[信息] 收到停止信号，正在关闭服务...")
        threading_shutdown(httpd)

    # 注册 Ctrl+C 处理并进入服务循环；poll_interval 控制检查 shutdown 的间隔。
    try:
        signal.signal(signal.SIGINT, _shutdown)
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    # 正常停止或异常退出都关闭服务，并清空本次运行留下的暂存文件。
    finally:
        threading_shutdown(httpd)
        pipeline.cleanup_staging(days_old=0)
        print("[信息] 服务已停止。")
    return 0


def threading_shutdown(httpd):
    """关闭服务，容忍已经关闭的情况。

    httpd.shutdown() 必须从另一个线程调用（它会等 serve_forever 退出），
    因此在信号处理里直接调用本函数是安全的：信号处理本身就在主线程，
    而 shutdown 只是设置一个标志，真正的退出由 serve_forever 返回完成。
    """
    # 已经关闭或重复调用时 shutdown 可能抛异常，这里忽略。
    try:
        httpd.shutdown()
    except Exception:
        pass


def _open_browser(url: str) -> bool:
    """用系统默认浏览器打开地址，失败只提示不抛异常。

    只在 start_web.bat 双击入口时被调用（内部开关 --open-browser）。
    纯命令行环境、远程会话或没有默认浏览器的机器上，
    webbrowser.open 可能返回 False 甚至抛异常——这些都不该让服务起不来，
    因为服务本身已经正常在跑了，用户手动输入地址一样能用。
    """
    try:
        import webbrowser
        ok = webbrowser.open(url)
        if ok:
            print("[信息] 已用默认浏览器打开：{0}".format(url))
        else:
            print("[提示] 未能自动打开浏览器，请手动复制上面的地址访问。")
        return bool(ok)
    # 无图形环境或没有默认浏览器时会抛异常，此时只提示，服务继续运行。
    except Exception as exc:
        print("[提示] 自动打开浏览器失败（{0}: {1}），请手动复制地址访问。"
              .format(type(exc).__name__, exc))
        return False


def _is_port_busy(host: str, port: int) -> bool:
    """试连接一下目标端口，判断是否已被占用。"""
    # 0.5 秒超时，避免不可达地址把启动检查拖住。
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        # connect_ex 返回 0 表示连接成功，说明端口已有服务在监听。
        return s.connect_ex((host, port)) == 0
    finally:
        s.close()


# 直接运行时作为脚本入口；被 run.py 导入时由 run.py 调用 main。
if __name__ == "__main__":
    sys.exit(main())
