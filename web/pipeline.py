# -*- coding: utf-8 -*-
"""M7 单次判定的编排层。

## 这个文件负责什么

用户在网页上传两张照片后，本模块把「图片字节」变成「三档结论 + 可复核证据」。
它不含任何 HTTP 代码，因此可以脱离服务直接被调用与验证——这是刻意分开的，
否则任何一次判定测试都要占用端口、起一个服务。

## 调用链路（与交接文档第七节一致）

    m0.prepare → m2.detect → m3.segment_to_boxes → m1.analyze / m4
               → m5.classify_dropping → m6.fuse_one

M1 的 analyze() 内部已经包含 M2 检测与部位指标，这里不重复调用检测器，
只把它的 locate_ok / quality 结果取出来当作 V11 的闸门。

## 三条硬约束（来自 README 验收项）

1. **V11 定位失败拒绝判定。** 定位置信度不足或图像质量不合格时，不进入
   融合，直接返回「请重拍」，不硬给健康结论。
2. **V8 至少两条可复核证据。** 结果里给出 6 个手工指标的实测值与健康参考值、
   3 个部位的重建 z、粪便偏离分，每一条都能被人工核对。
3. **粪便通道不输出病名。** 只用 m5.classify_dropping 的 shape_deviation，
   绝不读取它的 class_probs，界面层也不展示。

## 分数口径：为什么都要换算成「相对阈值的倍数」

m6.fuse_one 的入参是倍数（1.0 表示刚好达到阈值），而三路的原始分数量纲完全不同：
M1 是 z 分数、M4 是重建误差的 z、M5 是 0~1 的概率。若直接把原始值传进融合，
阈值就没意义了。因此这里统一做一次除法：原始分数 / 该路自己的阈值。

体态通道的合成按 config.WEB_POSTURE_COMBINE 取 M1 与 M4 的最大值，
与 M6 证据表「任一路明显偏离即建议就医」的原则保持一致，不引入新的权重。
"""

from __future__ import annotations

import base64
import os
import shutil
import threading
import time

import cv2
import numpy as np

import config as C
from modules import m1_classic_cv
from modules import m2_detector
from modules import m3_segment
from modules import m4_anomaly
from modules import m5_dropping
from modules import m6_fusion
from utils import common, imio


# ---------------------------------------------------------------- 全局状态

# GPU 推理串行锁。多标签页同时提交时，torch 的显存分配会交错，
# 轻则变慢，重则报 OOM 让人以为程序坏了。判定一次约 1~2 秒，
# 排队比报错好。用可重入锁不需要，因为判定内部不递归加锁。
_INFER_LOCK = threading.Lock()

# 权重缓存。四个模型加载一次约 2~4 秒，每次请求都重载会让 V9 的
# 「5 秒内返回」直接不可能。缓存后首次请求由 warmup() 提前预热。
_CACHE = {
    "m2": False,
    "m3": None,
    "m4": None,
    "m5": None,
}


# ---------------------------------------------------------------- 参考分布


def load_reference(force: bool = False) -> dict:
    """读取 outputs/ 里 M1、M4 的标定结果，作为判定基准。

    为什么必须读文件而不是现算：M1 的健康参考分布与阈值来自 46 张标定集的
    拟合（z 阈值 3.29），M4 的部位基线与阈值来自另外 48 张。这些数字是
    批量评估的产物，单张图算不出来。若文件缺失，界面无法给出有依据的结论，
    此时如实报错并提示先跑一次 run.py，而不是临时拍一个阈值。

    返回字典结构：
        m1_reference  各指标的 mean/std/p95 与方向、标签、部位归因
        m1_threshold  M1 的判定阈值（标定集 max-z 的 95 分位）
        m4_baselines  各部位的重建误差均值与标准差
        m4_threshold  M4 的判定阈值
        m5_thresholds 粪便偏离的三档阈值
    """
    # 命中缓存直接返回；force=True 用于自检，强制重新读盘。
    if not force and _CACHE.get("reference"):
        return _CACHE["reference"]

    # M1、M4 是判定基准，必须存在；M5 只用于阈值与准确率展示，缺失时不阻断。
    m1 = common.read_json(os.path.join(C.OUTPUT_DIR, "m1_result.json"), default=None)
    m4 = common.read_json(os.path.join(C.OUTPUT_DIR, "m4_result.json"), default=None)
    m5 = common.read_json(os.path.join(C.OUTPUT_DIR, "m5_result.json"), default=None)

    # 标定缺失在这里汇总成一条中文错误，界面会收到明确的重跑指引。
    problems = []
    if not m1 or not m1.get("ok"):
        problems.append("outputs/m1_result.json 缺失（体态通道的参考分布）")
    if not m4 or not m4.get("ok"):
        problems.append("outputs/m4_result.json 缺失（部位级重建的健康基线）")
    if problems:
        raise RuntimeError(
            "判定基准不可用：{0}。请先在项目根目录双击 start.bat 跑一次完整流程，"
            "生成 outputs/ 下的结果文件后再打开网页。".format("；".join(problems)))

    # 收成扁平字典：判定路径只读这里的字段，不再反复访问磁盘。
    ref = {
        "m1_reference": m1.get("reference", {}) or {},
        "m1_threshold": float(m1.get("threshold_used") or m1.get("threshold", {}).get("threshold_far") or 0.0),
        "m1_n_fit": m1.get("n_fit", 0),
        "m1_far": m1.get("false_alarm_rate", 0.0),
        "m4_baselines": m4.get("part_baselines", {}) or {},
        "m4_threshold": float(m4.get("threshold") or 0.0),
        "m4_mask_source": m4.get("mask_source", "unknown"),
        "m4_far": m4.get("false_alarm_rate", 0.0),
        "m5_thresholds": (m5 or {}).get("deviation_thresholds") or C.M5_DEVIATION_THRESHOLDS,
        "m5_accuracy": ((m5 or {}).get("classification") or {}).get("accuracy"),
    }

    # 阈值必须为正数；否则后续「距阈值倍数」没有意义，判定基准整体作废。
    if ref["m1_threshold"] <= 0:
        raise RuntimeError(
            "outputs/m1_result.json 中的判定阈值为 0，判定基准无效。"
            "请重新运行一次完整流程（双击 start.bat）后再试。")
    if not ref["m4_baselines"] or ref["m4_threshold"] <= 0:
        raise RuntimeError(
            "outputs/m4_result.json 中的部位基线或阈值为空，判定基准无效。"
            "请重新运行一次完整流程（双击 start.bat）后再试。")

    # 校验全部通过后才写缓存，失败时下次调用仍会重试读盘。
    _CACHE["reference"] = ref
    return ref


# ---------------------------------------------------------------- 权重预热


def warmup(verbose: bool = False) -> dict:
    """启动时预加载四个模型，把首次请求的等待挪到服务启动阶段。

    V9 要求上传后 5 秒内返回结论。torch 首次导入与四份权重加载合计约 3~5 秒，
    若留给首次请求，很容易踩线超时。因此服务启动后先跑一遍预热，
    界面上第一次提交就已经是热路径。

    任何一路加载失败都不抛出：M2 失败会退回启发式定位（置信度更低，
    V11 闸门会挡住），M3 失败会让 M4 退回几何切分（结果里标注降级），
    M4/M5 权重缺失则对应通道不可用。这些都在返回值的 m2/m3/m4/m5/torch/errors
    字段里如实反映。
    """
    # 返回结构：各模块就绪布尔值、torch 是否可用，以及逐模块错误信息。
    info = {"m2": False, "m3": False, "m4": False, "m5": False,
            "torch": False, "errors": {}}

    # 预热与正式判定共用一把推理锁，避免启动加载和第一个请求交错。
    with _INFER_LOCK:
        try:
            # M2 的权重由检测器模块自己缓存，这里只触发加载，不写 _CACHE。
            m2_detector._load_model()
            info["m2"] = True
        except Exception as exc:
            info["errors"]["m2"] = "{0}: {1}".format(type(exc).__name__, exc)

        try:
            # torch 单独探测：它缺失时 M3/M4/M5 的加载会在下面各自记录失败。
            import torch  # noqa: F401
            info["torch"] = True
        except Exception as exc:
            info["errors"]["torch"] = "{0}: {1}".format(type(exc).__name__, exc)

        dev = _device()

        try:
            _CACHE["m3"] = m3_segment.load_weights(dev)
            info["m3"] = _CACHE["m3"] is not None
        except Exception as exc:
            info["errors"]["m3"] = "{0}: {1}".format(type(exc).__name__, exc)

        try:
            _CACHE["m4"] = m4_anomaly.load_weights(device=dev)
            info["m4"] = _CACHE["m4"] is not None
        except Exception as exc:
            info["errors"]["m4"] = "{0}: {1}".format(type(exc).__name__, exc)

        try:
            # M5 的模型与它实际所在设备一起缓存，后续推理不必重复探测。
            model, mdev = m5_dropping.load_classifier(device=dev)
            _CACHE["m5"] = model
            _CACHE["m5_device"] = mdev
            info["m5"] = model is not None
        except Exception as exc:
            info["errors"]["m5"] = "{0}: {1}".format(type(exc).__name__, exc)

    if verbose:
        for k in ("m2", "m3", "m4", "m5"):
            print("  预热 {0}：{1}".format(k.upper(), "就绪" if info[k] else "不可用"))
        for k, v in info["errors"].items():
            print("  预热 {0} 出错：{1}".format(k, v))
    return info


def _device() -> str:
    """统一决定推理设备。显式指定是踩过坑的做法（README B11）。"""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


# ---------------------------------------------------------------- 上传落盘


def stage_upload(data: bytes, suffix: str, tag: str) -> str:
    """把上传字节写成临时文件，返回路径。

    为什么非落盘不可：M1 的 analyze() 与 M5 的 analyze() 都是按路径读图的接口，
    浏览器传来的却是内存字节。改接口会牵动六个模块，代价远大于落一个临时文件。

    写法沿用 README 坑 5 的教训：先写 .tmp、写完再原子改名。
    直接对目标名写入，一旦中途异常就会留下半截图片，
    后续读到它只会得到「读图失败」，查不出是上传中断还是图本身坏了。
    """
    imio.ensure_dir(C.WEB_UPLOAD_TMP)
    # 文件名由时间、tag 短哈希与进程号组成；判定在推理锁内串行，不会并发写坏同一路径。
    stamp = "{0}_{1}_{2}".format(
        time.strftime("%H%M%S"), common.stable_hash(tag, 8), os.getpid())
    tmp = os.path.join(C.WEB_UPLOAD_TMP, stamp + suffix + ".tmp")
    dst = os.path.join(C.WEB_UPLOAD_TMP, stamp + suffix)
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dst)
    # 无论写入或改名是否成功都清理残留 .tmp，成功路径下它已不存在。
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return dst


def cleanup_staging(days_old: int = 0) -> int:
    """清理上传临时目录，返回删除的文件数。

    服务每次启动时清一次，避免 outputs/web_tmp 长期堆积。
    只删本目录内的文件，不碰 outputs/ 下的其他任何产物。
    """
    if not os.path.isdir(C.WEB_UPLOAD_TMP):
        return 0
    n = 0
        # 只处理目录下的普通文件，子目录跳过、不递归。
    for name in os.listdir(C.WEB_UPLOAD_TMP):
        p = os.path.join(C.WEB_UPLOAD_TMP, name)
        if not os.path.isfile(p):
            continue
        try:
            # days_old>0 时按 mtime 只删老文件；服务启动与退出清理都用默认 0，即全部删除。
            if days_old > 0:
                age = (time.time() - os.path.getmtime(p)) / 86400.0
                if age < days_old:
                    continue
            os.remove(p)
            n += 1
        except OSError:
            continue
    return n


def preview_data_url(bgr, max_side: int = None) -> str:
    """把图像缩到指定长边后转成 data URL，供结果页内嵌显示。

    原图只用于计算，页面上不必承受十几兆的 base64：手机照片长边 4000px，
    直接内嵌会让浏览器排版卡住。这里缩到 640 再压成 JPEG q80，
    单张约 30~60 kB，两张合计不到 150 kB。
    """
    if bgr is None:
        return ""
    max_side = C.WEB_PREVIEW_MAX_SIDE if max_side is None else max_side
    small = imio.resize_max_side(bgr, max_side)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------- 体态通道


def _m1_block(analysis: dict, ref: dict) -> dict:
    """把 M1 的单图结果整理成「指标行 + 倍数」。

    每个指标行都带实测值、健康参考均值、参考 95 分位与 z 分数，
    这四列就是 V8 要求的「可复核」：别人拿着同一个参考文件能重算一遍。

    判定列用 max-z 与 M1 的标定阈值（3.29）比较，而不是 config 里的
    M1_Z_THRESHOLD（2.0）。原因是两者职责不同：2.0 只是 score_against_reference
    给单指标打的「是否值得一提」标记，真正决定结论的是标定集 95 分位。
    若拿 2.0 当判定门槛，误报率会从 6.8% 抬到 38% 以上（B6 已实测）。
    """
    scoring = analysis.get("scoring") or {}
    details = scoring.get("metrics") or {}
    threshold = ref["m1_threshold"]

    rows = []
    # 逐指标复制成前端可直接渲染的行结构，字段名与页面表格一一对应。
    for key, d in details.items():
        z = float(d.get("z", 0.0))
        rows.append({
            "key": key,
            "label": d.get("label", key),
            "part": d.get("part", "unknown"),
            "value": float(d.get("value", 0.0)),
            "z": z,
            "reference_mean": float(d.get("reference_mean", 0.0)),
            "reference_p95": float(d.get("reference_p95", 0.0)),
            # 用标定阈值判定，与最终结论同一个口径
            "exceeded": bool(z >= threshold),
            # 退化指标：标定集上近似常数，不参与判定。界面上要标出来，
            # 否则「0 次越界」会被误读成「这个指标表现很好」。
            "degenerate": bool(d.get("degenerate")),
            "degenerate_reason": d.get("degenerate_reason", ""),
        })
    # 按可疑程度降序，让越界的排在最前面，页面上不用滚动找
    rows.sort(key=lambda r: r["z"], reverse=True)

    # max-z 复用 M1 模块的函数，保证与离线评估同一口径。
    mz = float(m1_classic_cv.max_z(scoring))
    degenerate = [r for r in rows if r["degenerate"]]
    return {
        "max_z": mz,
        "threshold": threshold,
        # 统一换算成阈值倍数，供 M6 判定；阈值为 0 时防御性返回 0。
        "ratio": (mz / threshold) if threshold > 0 else 0.0,
        "metrics": rows,
        "n_metrics": len(rows),
        "n_effective_metrics": len(rows) - len(degenerate),
        # 退化指标单独列出 key 与原因，前端据此提示「不计入判定」。
        "degenerate_metrics": [r["key"] for r in degenerate],
        "degenerate_notes": [r["degenerate_reason"] for r in degenerate if r["degenerate_reason"]],
        "reference_n_fit": ref.get("m1_n_fit", 0),
        "reference_far": ref.get("m1_far", 0.0),
    }


def _m4_block(bgr, ref: dict) -> dict:
    """按 M3 掩码切出各部位，算各部位重建误差的 z 与最大 z。

    这里直接复用 M4 的 build_part_input 与 per_part_error，而不是重写一套：
    判定口径必须与批量评估完全一致，否则界面结论与批量评估会出现两套口径。
    """
    info = {"ok": False, "reason": "未初始化"}
    model = _CACHE.get("m4")
    if model is None:
        # 惰性加载：warmup() 只是「提前加载」，不是「必须前置」。
        # 这一点是实测出来的：契约测试直接调 analyze() 而没调 warmup()，
        # M4 与 M5 两路就静默消失，结论被降级成「建议观察」。
        # 服务路径下 warmup 一定会先跑，但预热时某一路加载失败后
        # 缓存里留下的是 None，若不在这里补一次，后续请求永远拿不到该通道。
        # 这与 M2 检测器惰性加载的做法一致。
        try:
            model = m4_anomaly.load_weights(device=_device())
        except Exception:
            model = None
        _CACHE["m4"] = model

    if model is None:
        return {"ok": False, "reason": "M4 权重不可用，体态通道仅由 M1 提供"}

    # 用 M3 掩码切出部位；note 记录切分来源与缺失部位。
    arr, note = m4_anomaly.build_part_input(bgr, use_m3=True)
    if arr is None:
        return {"ok": False, "reason": "部位切分失败"}

    import torch
    dev = _device()
    tensor = torch.from_numpy(arr[np.newaxis, ...]).float().to(dev)
    errs = m4_anomaly.per_part_error(model, tensor, dev)   # [1, 3]
    errs = errs[0]

    # 部位顺序与 M4 输出一致；中文标签用于表格和证据行。
    part_names = ["eye", "cere", "plumage"]
    part_labels = {"eye": "眼周", "cere": "蜡膜", "plumage": "躯干羽毛"}
    baselines = ref["m4_baselines"]
    threshold = ref["m4_threshold"]

    rows = []
    # 没有基线的部位跳过，不进入 rows。
    for i, name in enumerate(part_names):
        b = baselines.get(name)
        if not b:
            continue
        e = float(errs[i])
        # 标准差设下限，避免退化基线上除零。
        sd = float(max(b.get("std", 0.0), 1e-8))
        z = (e - float(b.get("mean", 0.0))) / sd
        rows.append({
            "key": name,
            "label": part_labels.get(name, name),
            "error": e,
            "mean": float(b.get("mean", 0.0)),
            "std": sd,
            "z": z,
            "exceeded": bool(z >= threshold),
        })
    rows.sort(key=lambda r: r["z"], reverse=True)

    # max-z 取三个部位的最大值，与 M4 模块内的 run_parts 口径一致
    maxz = max([r["z"] for r in rows], default=0.0)
    info = {
        "ok": bool(rows),
        "max_z": float(maxz),
        "threshold": threshold,
        # 与 M1 同口径：部位最大 z 除以阈值，作为体态倍数。
        "ratio": (maxz / threshold) if threshold > 0 else 0.0,
        "parts": rows,
        "active_parts": [r["key"] for r in rows],
        "mask_source": note.get("source", "unknown"),
        "missing_parts": note.get("missing_parts", []),
        "reference_far": ref.get("m4_far", 0.0),
    }
    info["reason"] = "正常" if info["ok"] else "各部位均无有效基线"
    return info


# ---------------------------------------------------------------- 粪便通道


def _m5_block(bgr, ref: dict) -> dict:
    """调用 M5 的单图推理，并把偏离分换算成倍数。

    只取 shape_deviation，不取 class_probs：class_probs 是健康/异常二分类概率，
    对鹦鹉没有意义，界面一律不展示（交接文档「七条事实」第 4 条）。

    倍数的除数是 mild 阈值（0.35）。这样 1.0 表示刚进入「轻度偏离」，
    0.65/0.35 ≈ 1.86 超过 fuse_one 的 strong 档（1.6），与 M5 自己的
    三档划分保持一致，不会出现两套标准互相矛盾。

    ## 关于「这张图里到底有没有粪便」

    这里只做图像质量检查（过暗、过曝、失焦、分辨率过低），**不判断
    照片内容是不是粪便**。原因是实测否定了那个想法，记录在 README B18：

    拿 30 张鹦鹉照片与 80 张真实粪便图（D2 四类各 20 张）分别过
    M5 的 segment_dropping，按它自己的 0.35 门槛统计通过率：

        鹦鹉照片        通过率 100.0%（置信度中位 1.000）
        D2/healthy      通过率  80.0%
        D2/cocci        通过率  70.0%
        D2/ncd          通过率  55.0%
        D2/salmo        通过率  35.0%

    鹦鹉图的通过率反而最高——因为「与背景色差最大的连通域」在鹦鹉照片上
    总是能找到一大块鸟，而在浅色粪便、白底拍摄的样本上反而容易失败。
    方向是反的，因此 segment_confidence 不能当「有没有粪便」的闸门，
    调阈值只会同时误伤真实粪便图并漏掉误用。

    结论：误把非粪便图当粪便图提交时，本系统无法识别，这是已知限制，
    已在界面声明与 README B18 中写明。不在这里假装能拦住。
    """
    # 唯一保留的闸门：图像质量。这一条与内容无关，只排除根本无法分析的照片。
    from modules import m0_preprocess as m0

    # mid 是白平衡、增强等中间结果，本流程不使用；只用预处理后的图。
    proc, mid = m0.prepare(bgr)
    if proc is None:
        return {"ok": False, "reason": "粪便照片预处理失败"}

    # 质量闸门与内容无关：只排除过暗、过曝、失焦、分辨率不足等无法分析的照片。
    quality = m0.image_quality(proc)
    if not quality.get("usable"):
        return {"ok": False,
                "reason": "粪便照片质量不合格（{0}），无法给出形态偏离".format(
                    quality.get("reason", "未知原因")),
                "quality": quality}

    # 记下分割信息供结果页显示，但不据此拦截
    _mask, seg_conf, seg_info = m5_dropping.segment_dropping(proc)

    model = _CACHE.get("m5")
    if model is None:
        # 惰性加载，理由同 _m4_block：warmup() 失败后缓存留 None，
        # 若不在调用点补一次，该通道会永久缺失。
        try:
            model, mdev = m5_dropping.load_classifier(device=_device())
            _CACHE["m5"] = model
            _CACHE["m5_device"] = mdev
        except Exception:
            model = None
    if model is None:
        return {"ok": False, "reason": "M5 权重不可用，粪便通道证据缺失"}

    res = m5_dropping.classify_dropping(bgr, model=model,
                                        device=_CACHE.get("m5_device"))
    if not res.get("ok"):
        return {"ok": False, "reason": res.get("reason", "粪便通道推理失败")}

    dev_score = float(res.get("shape_deviation", 0.0))
    th = ref.get("m5_thresholds") or {}
    # mild 阈值非法或缺省时回退 0.35，保证 ratio 的分母有效。
    mild = float(th.get("mild", 0.35))
    mild = mild if mild > 0 else 0.35

    # 返回结构：偏离分与三档阈值/倍数给判定和证据行，分割信息只作展示。
    return {
        "ok": True,
        "deviation": dev_score,
        "level": res.get("deviation_level", ""),
        "mild_threshold": mild,
        "strong_threshold": float(th.get("strong", 0.65)),
        "ratio": dev_score / mild,
        "segment_confidence": float(seg_conf),
        "segment": seg_info,
        "note": res.get("note", ""),
    }


# ---------------------------------------------------------------- 主流程


def _evidence_lines(m1b, m4b, m5b, decision: dict) -> list:
    """组装给用户看的证据清单，每条都必须能独立成立。

    V8 要求「至少两条可复核证据」。这里不按「有几条就写几条」拼，
    而是按通道各取最可疑的那一项，再补上结论本身依据的规则：
    正常样本上最大的 z 往往在 1.5 左右，仍然要显示出来，
    因为「离阈值有多远」本身就是证据，不能因为没越界就不给。
    """
    rows = []

    # 体态通道两条证据：最可疑单指标，以及整体 max-z 与阈值倍数。
    if m1b.get("ok"):
        # metrics 已按 z 降序，第一条即当前最可疑的指标。
        top = (m1b.get("metrics") or [{}])[0]
        rows.append({
            "channel": "体态",
            "source": "M1 传统指标",
            "text": "{0}：{1:.3f}，健康参考均值 {2:.3f}，z = {3:.2f}".format(
                top.get("label", "—"), top.get("value", 0.0),
                top.get("reference_mean", 0.0), top.get("z", 0.0)),
            "detail": "判定阈值 z ≥ {0:.2f}（标定集 {1} 张的 95% 分位）".format(
                m1b.get("threshold", 0.0), m1b.get("reference_n_fit", 0)),
            "flagged": bool(top.get("exceeded")),
        })
        # 第二条说明「单次判定」口径与有效指标数，避免读者逐项误判。
        rows.append({
            "channel": "体态",
            "source": "M1 单次判定",
            "text": "{0} 个有效指标取最大 z = {1:.2f}，距阈值 {2:.2f} 倍".format(
                m1b.get("n_effective_metrics") or len(m1b.get("metrics") or []),
                m1b.get("max_z", 0.0), m1b.get("ratio", 0.0)),
            "detail": "只做一次判定，避免逐指标判定的多重比较抬高误报率",
            "flagged": bool(m1b.get("max_z", 0.0) >= m1b.get("threshold", 1e9)),
        })

    # 部位级证据带上切分来源和参与部位，便于人工复核。
    if m4b.get("ok"):
        top = (m4b.get("parts") or [{}])[0]
        active_parts = m4b.get("active_parts") or []
        if active_parts:
            part_text = "参与判定的 %d 个部位（%s）" % (
                len(active_parts),
                "、".join(r.get("label", r.get("key", ""))
                          for r in (m4b.get("parts") or [])
                          if r.get("key") in active_parts))
        else:
            part_text = "各部位"
        rows.append({
            "channel": "体态",
            "source": "M4 部位级重建",
            "text": "{0}重建误差 {1:.5f}，健康基线 {2:.5f}±{3:.5f}，z = {4:.2f}".format(
                top.get("label", "—"), top.get("error", 0.0),
                top.get("mean", 0.0), top.get("std", 0.0), top.get("z", 0.0)),
            "detail": "部位切分来源：{0}；取{1}中的最大 z，阈值 {2:.2f}".format(
                m4b.get("mask_source", "—"), part_text,
                m4b.get("threshold", 0.0)),
            "flagged": bool(top.get("exceeded")),
        })

    # 粪便通道只给形态偏离程度与阈值倍数，不出现病名或分类概率。
    if m5b.get("ok"):
        rows.append({
            "channel": "粪便",
            "source": "M5 形态偏离",
            "text": "形态偏离程度 {0:.3f}（{1}），mild 阈值 {2:.2f}".format(
                m5b.get("deviation", 0.0), m5b.get("level", "—"),
                m5b.get("mild_threshold", 0.0)),
            "detail": "偏离分 = 1 − P(健康形态)，不指向任何病名；记为 {0:.2f} 倍阈值".format(
                m5b.get("ratio", 0.0)),
            "flagged": bool(m5b.get("ratio", 0.0) >= 1.0),
        })

    # 融合规则行始终存在：说明命中的规则、是否降级。
    rows.append({
        "channel": "融合",
        "source": "M6 规则层",
        "text": "命中规则 {0}：{1}".format(
            decision.get("rule", "—"), decision.get("reason", "")),
        "detail": "两路证据组合成三档结论；缺任一路即降级，不硬给健康",
        "flagged": decision.get("code") != "healthy",
    })
    return rows


def _one_posture(item, ref: dict) -> dict:
    """判定一张体态照片，返回该张的完整证据块。

    参数 item 是 (bytes, suffix, filename) 三元组。filename 只用于在结果页
    上告诉用户「这一条对应你选的哪张图」，不参与计算。

    ## 为什么单张失败要返回 ok=False 而不是抛异常

    多张上传时，一张拍糊的图不应让整批判定崩掉。调用方（analyze）据此
    把该张标记为「已跳过」并继续处理其余照片——这是用户确认过的口径：
    单张不可用就跳过并标注原因，用剩下可用的照片判定。

    ## V11 闸门位置

    定位失败与质量不合格都在本函数内拦下（result_usable=False），
    返回的 reason 直接用于界面提示重拍。这样多张里每一张都各自过闸门，
    不会出现「第一张可用就放行整批」的漏洞。
    """
    data, suffix, fname = item
    bgr = _decode(data)
    if bgr is None:
        return {"ok": False, "file": fname,
                "reason": "无法解码（可能不是有效图片，或文件已损坏）"}

    # 解码成功后才落盘，非图片内容不会在暂存目录留下文件。
    path = stage_upload(data, suffix, "posture")
    m1_raw = m1_classic_cv.analyze(path, ref=ref["m1_reference"])
    if not m1_raw.get("ok"):
        return {"ok": False, "file": fname,
                "reason": "处理失败：{0}".format(m1_raw.get("reason", "未知原因")),
                "preview": preview_data_url(bgr)}

    # V11 闸门：定位置信度不足或质量不合格都记为该张不可用。
    if not m1_raw.get("result_usable"):
        return {"ok": False, "file": fname,
                "reason": m1_raw.get("unusable_reason", "无法可靠定位鹦鹉主体"),
                "locate_confidence": m1_raw.get("locate_confidence"),
                "quality": m1_raw.get("quality"),
                "preview": preview_data_url(bgr)}

    # M1 证据块，附上定位置信度与主体信息供结果页显示。
    m1b = _m1_block(m1_raw, ref)
    m1b["ok"] = True
    m1b["locate_confidence"] = float(m1_raw.get("locate_confidence", 0.0))
    m1b["subject"] = m1_raw.get("subject")

    m4b = _m4_block(bgr, ref)

    # 单张内的体态合成：M1 与 M4 按 config.WEB_POSTURE_COMBINE 取最大倍数。
    ratio = m1b["ratio"]
    if m4b.get("ok"):
        if C.WEB_POSTURE_COMBINE != "max":
            raise ValueError("不支持的 WEB_POSTURE_COMBINE：%s" % C.WEB_POSTURE_COMBINE)
        ratio = max(ratio, m4b["ratio"])

    return {
        "ok": True,
        "file": fname,
        "ratio": ratio,
        "m1": m1b,
        "m4": m4b,
        "preview": preview_data_url(bgr),
    }


def _one_dropping(item, ref: dict) -> dict:
    """判定一张粪便照片。结构与 _one_posture 对称，便于前端统一渲染。"""
    data, suffix, fname = item
    bgr = _decode(data)
    if bgr is None:
        return {"ok": False, "file": fname,
                "reason": "无法解码（可能不是有效图片，或文件已损坏）"}

    # 粪便通道只调用形态偏离；失败时把原因与预览返回上层。
    m5b = _m5_block(bgr, ref)
    if not m5b.get("ok"):
        return {"ok": False, "file": fname,
                "reason": m5b.get("reason", "粪便通道推理失败"),
                "preview": preview_data_url(bgr)}

    # 文件名与预览附到证据块上，返回结构与 _one_posture 对齐。
    m5b["file"] = fname
    m5b["preview"] = preview_data_url(bgr)
    return m5b


def _worst(items) -> dict:
    """从多张的判定结果中取「最差」的那一张。

    取最差而不是取平均，理由写在 config.WEB_MULTI_COMBINE：
    一张明显异常的照片若被其他正常照片平均掉就会漏判，而漏判的代价
    高于误报。这与 M1「取 max-z 单次判定」、M6「任一路明显偏离即建议就医」
    是同一条原则。

    只统计 ok=True 的项。不可用的照片已在调用方被标为跳过，
    不参与比较——否则一张拍糊的图会把整批拖成拒绝。
    """
    # 只比较可用项；跳过项已在上层标注，不参与最差比较。
    valid = [it for it in items if it.get("ok")]
    if not valid:
        return None
    # 按 ratio 取最大；缺失的 ratio 按 0 处理。
    best = max(valid, key=lambda it: float(it.get("ratio") or 0.0))
    return best


def analyze(posture_items, dropping_items, verbose: bool = False) -> dict:
    """单次判定的对外入口：两类照片（可多张）→ 一条结构化结论。

    参数都是列表，每项为 (bytes, suffix, filename)。
    上限由 config.WEB_MAX_POSTURE / WEB_MAX_DROPPING 控制，超出部分由
    调用方（HTTP 层）截断并提示，本函数只处理真正收到的张数。

    ## 合成口径（用户已确认）

    1. **取最差**：每张各自算出「距阈值的倍数」，体态取所有可用张的最大值，
       粪便同理。任一照片异常就按该张计。
    2. **跳过不可用**：定位失败、质量不合格、解码失败的张标为跳过并给出原因，
       不参与合成。
    3. **全部不可用则拒绝判定**：体态一张可用的都没有时，按 V11 拒绝，
       不硬给结论；粪便全部不可用时传 None 给 M6，走 R0 降级路径。

    ## 返回值

    ok 表示「本次判定是否成功执行」，与结论是否为「健康」无关。
    定位全部失败时 ok=False 且没有 verdict，避免把「没判定」误读成「判了健康」。
    """
    t0 = time.time()
    # 判定基准在推理锁外加载；缓存命中时几乎无开销。
    ref = load_reference()

    posture_items = list(posture_items or [])
    dropping_items = list(dropping_items or [])

    # 两类照片都必须至少有可用输入，缺一类直接拒绝。
    if not posture_items:
        return _refuse("missing_images", "缺少必需的体态照片。", t0)
    if not dropping_items:
        return _refuse("missing_images", "缺少必需的粪便照片。", t0)

    # 所有推理在全局锁内串行；单张失败在 _one_* 内转成 ok=False，不抛异常。
    with _INFER_LOCK:
        p_rows = [_one_posture(it, ref) for it in posture_items]
        d_rows = [_one_dropping(it, ref) for it in dropping_items]

    # 按可用与跳过分组，后续合成和证据只取可用项。
    p_ok = [r for r in p_rows if r.get("ok")]
    d_ok = [r for r in d_rows if r.get("ok")]
    p_skip = [r for r in p_rows if not r.get("ok")]
    d_skip = [r for r in d_rows if not r.get("ok")]

    # 兼容字段取每组第一张的预览；*_list 保留全部，供多张渲染。
    preview = {
        "posture": p_rows[0].get("preview", "") if p_rows else "",
        "dropping": d_rows[0].get("preview", "") if d_rows else "",
        "posture_list": [r.get("preview", "") for r in p_rows],
        "dropping_list": [r.get("preview", "") for r in d_rows],
    }

    # V11：体态照片全都不可用 → 拒绝判定，不硬给结论。
    # 只给一张时的行为与改动前完全一致，不会因为支持多张而放宽这条闸门。
    if not p_ok:
        reasons = "；".join(
            "{0}：{1}".format(r.get("file") or "未命名", r.get("reason", ""))
            for r in p_skip)
        return _refuse(
            "locate_failed",
            "所选体态照片均无法可靠定位鹦鹉主体（{0}）。请让鸟占据画面更大面积后重拍。"
            .format(reasons or "原因未知"),
            t0, preview=preview,
            skipped_posture=len(p_skip), total_posture=len(p_rows))

    # 多张取最差：各自从可用项中选 ratio 最大的一张作为证据来源。
    p_best = _worst(p_ok)
    d_best = _worst(d_ok)

    posture_ratio = float(p_best.get("ratio") or 0.0)

    # 粪便全部不可用时传 None，交给 M6 走 R0 降级。绝不补 0.0——
    # 那等于把「没测到」当成「正常」，正是 R0 要防的事。
    dropping_ratio = float(d_best.get("ratio")) if d_best else None

    # fuse_one 接收阈值倍数；粪便通道缺失时传 None，由 M6 走 R0 降级。
    decision = m6_fusion.fuse_one(posture_ratio, dropping_ratio)

    m1b = p_best.get("m1") or {}
    m4b = p_best.get("m4") or {}

    # 证据行优先取「最差那张」的指标；该张不可用时不会有这种情况，
    # 因为 p_ok 已过滤。粪便证据取最差的那张。
    m5b = d_best or {"ok": False, "reason": "粪便照片均不可用，该通道证据缺失"}

    # 顶层字段直接对应 M6 结论；其余按体态、粪便、跳过、证据、预览、声明与基准分组。
    out = {
        "ok": True,
        # code 为机器可读档位（healthy/watch/vet），degraded 表示证据不全被降级。
        "verdict": decision.get("verdict"),
        "code": decision.get("code"),
        "rule": decision.get("rule"),
        "reason": decision.get("reason"),
        "degraded": bool(decision.get("degraded")),
        "missing_channels": decision.get("missing_channels", []),
        # 体态汇总：ratio 是判定用的倍数，from_file 指出结论依据的那张，rows 为逐张摘要。
        "posture": {
            "ok": True,
            "ratio": posture_ratio,
            "m1": m1b,
            "m4": m4b,
            # 该结论依据的是哪一张，页面上要能指出来
            "from_file": p_best.get("file"),
            "n_provided": len(p_rows),
            "n_usable": len(p_ok),
            "rows": _row_summary(p_rows),
        },
        # 粪便证据块；全部不可用时为 ok=False 并携带原因。
        "dropping": m5b,
        # 逐张摘要与体态 rows 同构，前端共用渲染逻辑。
        "dropping_rows": _row_summary(d_rows),
        # 被跳过的照片及原因，前端用来解释哪些图没被采用。
        "skipped": {
            "posture": [{"file": r.get("file"), "reason": r.get("reason")}
                        for r in p_skip],
            "dropping": [{"file": r.get("file"), "reason": r.get("reason")}
                         for r in d_skip],
        },
        # V8 的可复核证据行，由 _evidence_lines 组装。
        "evidence": _evidence_lines(m1b, m4b, m5b, decision),
        "preview": preview,
        # 固定声明集中返回，成功页与拒绝页共用一份文案。
        "disclaimers": _disclaimers(),
        # 判定基准摘要随结果回传，页面不用再读 outputs 下的文件。
        "reference_summary": {
            "m1_threshold": ref["m1_threshold"],
            "m1_far": ref["m1_far"],
            "m4_threshold": ref["m4_threshold"],
            "m4_far": ref["m4_far"],
            "m5_mild": (ref.get("m5_thresholds") or {}).get("mild"),
            "m5_strong": (ref.get("m5_thresholds") or {}).get("strong"),
        },
        "elapsed": round(time.time() - t0, 2),
    }

    if verbose:
        print("  判定完成：{0}（{1}），体态 {2}/{3} 张可用、粪便 {4}/{5} 张可用，耗时 {6:.2f}s"
              .format(out["verdict"], out["rule"], len(p_ok), len(p_rows),
                      len(d_ok), len(d_rows), out["elapsed"]))
    return out


def _row_summary(rows) -> list:
    """把每张照片的判定压成一行摘要，供结果页按张列出明细。"""
    # 每项统一为 file/ok/ratio/level/preview/reason；跳过项 ratio 为 None、level 为「已跳过」。
    out = []
    for r in rows:
        if r.get("ok"):
            out.append({
                "file": r.get("file"),
                "ok": True,
                "ratio": float(r.get("ratio") or 0.0),
                "level": _level_text(r.get("ratio")),
                "preview": r.get("preview", ""),
                "reason": "",
            })
        else:
            out.append({
                "file": r.get("file"),
                "ok": False,
                "ratio": None,
                "level": "已跳过",
                "preview": r.get("preview", ""),
                "reason": r.get("reason", "不可用"),
            })
    return out


def _level_text(ratio) -> str:
    """把倍数翻成与 M6 一致的三档措辞，便于页面与结论对照。"""
    if ratio is None:
        return "—"
    r = float(ratio)
    # 阈值线与 M6 默认 mild=1.0、strong=1.6 对应，改口径需同步 m6_fusion。
    if r < 1.0:
        return "未见明显偏离"
    if r < 1.6:
        return "轻度偏离"
    return "明显偏离"


def _disclaimers() -> list:
    """界面必须显示的声明。集中一处，避免结果页与拒绝页两处措辞不一致。"""
    return [
        "本系统只做外观筛查，不能替代兽医诊断。最终判断请交给有执业资格的兽医。",
        "粪便通道的训练数据为家禽粪便，未经鹦鹉物种验证，只输出形态偏离程度，不输出病名。",
        "本项目不报召回率：手上没有真实病鸟照片，任何召回数字都只能来自人造扰动。",
        "系统无法自动识别照片里「是否真的有粪便」：实测分割置信度在鹦鹉照片上"
        "通过率 100%、在真实粪便图上只有 35%~80%，方向相反，不能作为判据"
        "（详见 README B18）。请务必确认上传的是真正的粪便照片。",
        "请确认上传方站在主人一侧：所有照片应由同一只鸟、相近时间拍摄。"
        "系统不会检查这一点。",
    ]


def _refuse(code: str, message: str, t0: float, preview: dict = None,
            **extra) -> dict:
    """构造「拒绝判定」的结果。

    V11 的落点：定位失败时不给结论。这里刻意不填 verdict 字段，
    只给 refuse 说明，让界面上不可能把它渲染成三档之一。
    前端按 ok=False + refuse 渲染红色提示块，见 static/app.js。
    """
    out = {
        "ok": False,
        "verdict": None,
        "refuse": {"code": code, "message": message},
        # 预览字段保持与成功结果同构，前端不必为拒绝分支另写一套读取逻辑。
        # 多张支持后增加了 *_list，两处都填，避免前端拿到 None。
        "preview": preview or {"posture": "", "dropping": "",
                               "posture_list": [], "dropping_list": []},
        "disclaimers": _disclaimers(),
        "elapsed": round(time.time() - t0, 2),
    }
    # extra 由调用方补充（如 skipped_posture/total_posture），在这里并入输出。
    out.update(extra)
    return out


def _decode(data: bytes):
    """把上传字节解成 BGR 图，失败返回 None。

    走 np.frombuffer + imdecode 而不是先写盘再 imread：少一次磁盘往返，
    也避开中文路径问题（README 坑 1 的同一条通路）。
    """
    # 空字节直接返回 None，避免 cv2.imdecode 收到空数组。
    if not data:
        return None
    try:
        buf = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


# ---------------------------------------------------------------- 模块自检


def selfcheck(verbose: bool = False) -> dict:
    """供 run.py 把 M7 当第 8 个模块跑的自检，不加载模型、不监听端口。

    ## 为什么自检不启动服务

    run.py 的定位是「一次运行完整呈现各模块状态，且不让检查的人等」
    （见 run.py 文件头）。若 M7 这个模块在自检里起一个常驻服务，
    run.py 永远不返回，后面的汇总也打不出来，V1 与 V2 两条验收直接失效。

    因此这里只验证「网页能不能正常工作」所依赖的静态条件：
      1. 判定基准（outputs/m1_result.json、m4_result.json）可读且阈值有效；
      2. 四个权重文件都在；
      3. 静态资源齐备且能读；
      4. multipart 解析能正确切出中文文件名与二进制内容。

    第 4 项用一段内存里现造的请求体做，不碰网络。这一项最有价值：
    它是本项目唯一自写的协议层代码，且 Python 3.13 下没有标准库可对照
    （B18），出问题的概率最高。

    返回结构与 run.py 的模块约定一致：ok 表示自检是否全部通过，
    checks 里逐项列出，失败项附原因。
    """
    from web import server

    # 每项检查统一为 {name, ok, detail}，供 run.py 汇总与打印。
    checks = []

    def add(name, ok, detail=""):
        """记录一项自检结果。

        参数 name 为检查项名称，ok 表示是否通过，detail 为失败原因或补充说明。
        """
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. 判定基准
    try:
        # force=True 强制重读 outputs，避免缓存掩盖文件缺失或损坏。
        ref = load_reference(force=True)
        add("判定基准可读", True,
            "M1 阈值 z≥{0:.2f}（{1} 张标定）、M4 阈值 z≥{2:.2f}".format(
                ref["m1_threshold"], ref.get("m1_n_fit", 0), ref["m4_threshold"]))
    except Exception as exc:
        ref = {}
        add("判定基准可读", False, str(exc))

    # 2. 权重
    # M3/M4/M5 的权重路径由 config 给出，逐个判断是否存在。
    for label, path in (("M3 分割权重", C.M3_WEIGHTS),
                        ("M4 自编码器权重", C.M4_WEIGHTS),
                        ("M5 粪便分类器权重", C.M5_WEIGHTS)):
        exists = os.path.exists(path)
        add(label, exists, "已就位" if exists else "缺失：{0}".format(path))

    # M2 检测器的权重在 torch_hub 下，路径由 torchvision 决定，
    # 这里只检查目录非空，不硬编码文件名（文件名随版本可能变化）。
    hub = os.path.join(C.ROOT, "models", "torch_hub")
    n_hub = 0
    for base, _dirs, names in os.walk(hub):
        n_hub += sum(1 for n in names if n.endswith((".pth", ".pt")))
    add("M2 检测器权重", n_hub > 0,
        "已就位（{0} 个文件）".format(n_hub) if n_hub else "缺失：{0}".format(hub))

    # 3. 静态资源
    # 静态资源相对本文件定位，不依赖启动时的工作目录。
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    for name in ("index.html", "app.js", "style.css"):
        p = os.path.join(static_dir, name)
        # 必须存在且非空：空文件会让页面或脚本加载失败。
        exists = os.path.isfile(p) and os.path.getsize(p) > 0
        add("静态资源 {0}".format(name), exists,
            "已就位" if exists else "缺失或为空：{0}".format(p))

    # 4. multipart 解析自测。构造含中文文件名与二进制内容的表单，
    #    验证能切出两段、文件名还原、正文不丢字节。
    #    这是本项目唯一自写的协议层代码，出错概率最高。
    try:
        boundary = b"----ParrotLensSelfCheck"
        payload = b"\xff\xd8\xff\xe0" + bytes(range(64)) + b"\r\n--fake\r\n"
        body = (
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="posture"; filename="\xe4\xbd\x93\xe6\x80\x81.jpg"\r\n'
            b"Content-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="dropping"; filename="\xe7\xb2\xaa\xe4\xbe\xbf.png"\r\n'
            b"Content-Type: image/png\r\n\r\n" + b"\x89PNG\r\n\x1a\n" + b"\x00" * 16 + b"\r\n"
            b"--" + boundary + b"--\r\n"
        )
        # 调用服务端真实解析函数，验证切分、中文文件名与二进制保真。
        parts = server.parse_multipart(body, boundary)
        got = {p.name: p for p in parts}
        ok_parse = (
            len(parts) == 2
            and got.get("posture") and got["posture"].data == payload
            and got["posture"].filename == "体态.jpg"
            and got.get("dropping") and got["dropping"].data.startswith(b"\x89PNG")
        )
        add("multipart 解析自测", ok_parse,
            "两段切分、中文文件名、二进制正文均正确" if ok_parse
            else "切出 {0} 段，与预期 2 段不符或内容被截断".format(len(parts)))
    except Exception as exc:
        add("multipart 解析自测", False,
            "{0}: {1}".format(type(exc).__name__, exc))

    # 5. 张数上限是否落在合理范围
    add("多张上传上限", C.WEB_MAX_POSTURE >= 1 and C.WEB_MAX_DROPPING >= 1,
        "体态 ≤{0} 张、粪便 ≤{1} 张".format(C.WEB_MAX_POSTURE, C.WEB_MAX_DROPPING))

    n_fail = sum(1 for c in checks if not c["ok"])
    # 返回结构与 run.py 的模块约定一致，另附 web_url/limits/combine 供汇总显示。
    out = {
        "module": "m7",
        "ok": n_fail == 0,
        "status": "ready" if n_fail == 0 else "issues",
        "n_checks": len(checks),
        "n_failed": n_fail,
        "checks": checks,
        "web_url": "http://{0}:{1}".format(C.WEB_HOST, C.WEB_PORT),
        "limits": {"posture": C.WEB_MAX_POSTURE, "dropping": C.WEB_MAX_DROPPING},
        "combine": C.WEB_MULTI_COMBINE,
        "reason": "" if n_fail == 0 else "；".join(
            c["name"] for c in checks if not c["ok"]),
        "note": ("本模块不启动服务，只做静态自检。"
                 "要打开界面请双击 start.bat --web，"
                 "或运行 python run.py --web。"),
    }

    if verbose:
        for c in checks:
            print("  {0} {1}{2}".format(
                "[通过]" if c["ok"] else "[失败]", c["name"],
                "：" + c["detail"] if c["detail"] else ""))

    return out
