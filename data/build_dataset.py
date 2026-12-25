# -*- coding: utf-8 -*-
"""数据集构建与 manifest 生成。

这个脚本承担两件事，性质完全不同，必须分开说清楚。

第一件事是**组织真实数据**：把 D1 / D2 / D3 三层数据的路径、标签、来源、许可
写进 manifest.json，作为全项目唯一的数据索引。

第二件事是**生成受控验证数据**：在真实照片尚未到位时，合成一批严格可控的
图像，让 M0 与 M1 能立刻跑出真实数字。

这里必须把合成数据的定位说透，否则会误导读者：合成验证集里的「异常」是我
按已知参数画出来的（眼周更红、羽毛纹理更乱、蜡膜高光碎裂），模型能检出它们
只证明管线接得通、指标算得对，**完全不构成对真实世界里鹦鹉病变检出的证据**。
因此：
- 合成数据的标签在 manifest 里标记 source=SYNTHETIC；
- 所有基于合成集的指标在输出时强制带上「受控验证」字样；
- 阶段二真实数据到位后，run.py 自动优先使用真实数据，合成集只留作回归测试。

用法：
    python build_dataset.py              # 构建 manifest 并生成合成验证数据
    python build_dataset.py --only-real  # 只扫描真实数据，不生成合成集
    python build_dataset.py --force      # 强制重新生成合成集
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# 本文件位于 data/ 子目录，直接执行时 sys.path[0] 是 data/；
# 把项目根加入导入路径，才能找到 config 与 utils。
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio

# 合成图统一尺寸。选 480x640 是因为它足够让各部位框有几十像素，
# 又不至于让批量生成太慢。
SYN_W, SYN_H = 640, 480


# ---------------------------------------------------------------- 合成：健康


def _bird_colors(rng):
    """常见家养鹦鹉的体色组合。用真实物种的配色，让图像不至于太离谱。"""
    palette = [
        ((80, 200, 90), (60, 170, 70)),      # 绿色系（虎皮、和尚）
        ((90, 190, 230), (70, 150, 200)),    # 黄色系（玄凤、牡丹）
        ((200, 200, 200), (170, 170, 170)),  # 白色系（玄凤白化）
        ((120, 120, 210), (100, 100, 180)),  # 蓝紫系（虎皮蓝）
        ((140, 160, 200), (110, 130, 170)),  # 灰蓝（灰鹦鹉偏灰）
    ]
    # 每项为 (亮色, 暗色) 两个 BGR 候选；当前 make_healthy 只用前一个，
    # 第二个尚无调用方。rng 由调用方按 seed 初始化，配色随 seed 可复现。
    return palette[rng.randint(0, len(palette))]


# 部位的布局比例，全部相对主体框 (subj_w, subj_h)。
# 这些比例不是随手写的，而是与 config.M1_REGIONS 的部位框对齐：
#   - 双眼落在 eye_left / eye_right 两个区域内部
#   - 蜡膜落在 cere 区域
#   - 躯干落在 plumage 区域
# 之所以必须对齐，是因为 M1 的部位框现在由固定比例推导。若合成鸟的各部位
# 与这套比例错位，测出来的指标反映的就是「几何对不上」而不是「方法行不行」，
# 那样这个验证集就失去了意义。真实数据到位后，部位框改由 M3 分割掩码给出，
# 那时这套比例就不再是约束。
LAYOUT = {
    "head_c": (0.50, 0.17),     # 头部中心
    "head_rx": 0.32,
    "head_ry": 0.15,
    "eye_dx": 0.20,             # 双眼相对头部中心的水平偏移
    "eye_dy": 0.02,
    "eye_r": 0.045,
    "cere_c": (0.50, 0.27),     # 蜡膜中心
    "cere_r": 0.075,
    "body_c": (0.50, 0.55),
    "body_rx": 0.38,
    "body_ry": 0.25,
}


def _pt(frac_xy, subj_w, subj_h):
    """把相对坐标换算成像素坐标。"""
    return int(round(frac_xy[0] * subj_w)), int(round(frac_xy[1] * subj_h))


def _render_bird(rng, subj_w, subj_h, body_color, seed):
    """在主体框内绘制一只简化鹦鹉。

    刻意不追求写实，只保证三件事：主体与背景可分（供主体定位）、各部位
    落在 LAYOUT 约定的相对位置（供部位框落点合理）、纹理强度可调（供
    羽毛粗糙度指标有区分度）。写实度不是目的，可控性才是。

    返回 (画布, 前景掩码, 几何字典)。几何字典会被异常绘制直接复用，
    这样异常斑块一定画在同一只鸟身上，不会因为重算随机数而错位。
    """
    # 待确认：形参 seed 在函数体内没有用到，随机性全部来自传入的 rng。
    canvas = np.zeros((subj_h, subj_w, 3), np.uint8)
    mask = np.zeros((subj_h, subj_w), np.uint8)

    body_c = _pt(LAYOUT["body_c"], subj_w, subj_h)
    body_axes = (int(LAYOUT["body_rx"] * subj_w), int(LAYOUT["body_ry"] * subj_h))
    head_c = _pt(LAYOUT["head_c"], subj_w, subj_h)
    head_axes = (int(LAYOUT["head_rx"] * subj_w), int(LAYOUT["head_ry"] * subj_h))
    cere_c = _pt(LAYOUT["cere_c"], subj_w, subj_h)
    cere_r = max(4, int(LAYOUT["cere_r"] * subj_w))

    eye_r = max(3, int(LAYOUT["eye_r"] * subj_w))
    eye_dx = int(LAYOUT["eye_dx"] * subj_w)
    eye_dy = int(LAYOUT["eye_dy"] * subj_h)
    eye_left = (head_c[0] - eye_dx, head_c[1] + eye_dy)
    eye_right = (head_c[0] + eye_dx, head_c[1] + eye_dy)

    # 尾羽：从躯干下缘延伸到主体框底部
    tail = np.array([
        [int(0.36 * subj_w), int(0.78 * subj_h)],
        [int(0.64 * subj_w), int(0.78 * subj_h)],
        [int(0.58 * subj_w), int(0.995 * subj_h)],
        [int(0.42 * subj_w), int(0.995 * subj_h)],
    ], dtype=np.int32)

    # 先铺一层极淡的体色底，避免纯黑被当成「背景」而与主体混淆
    cv2.ellipse(canvas, body_c, body_axes, 0, 0, 360, body_color, -1, cv2.LINE_AA)
    cv2.fillPoly(canvas, [tail], body_color, cv2.LINE_AA)
    cv2.ellipse(canvas, head_c, head_axes, 0, 0, 360, body_color, -1, cv2.LINE_AA)

    # 掩码同步绘制，用于把背景隔开
    cv2.ellipse(mask, body_c, body_axes, 0, 0, 360, 255, -1)
    cv2.fillPoly(mask, [tail], 255)
    cv2.ellipse(mask, head_c, head_axes, 0, 0, 360, 255, -1)

    # 羽毛纹理：幅度很小，保证健康态的拉普拉斯方差不至于过低
    grain = rng.normal(0, 3.0, (subj_h, subj_w, 3))
    canvas = np.clip(canvas.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    canvas[mask == 0] = 0

    # 眼睛：小而清晰，带高光点
    for center in (eye_left, eye_right):
        cv2.circle(canvas, center, eye_r, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(canvas, (center[0] - 1, center[1] - 1), max(1, eye_r // 3),
                   (235, 235, 235), -1, cv2.LINE_AA)

    # 蜡膜：喙根处一块略亮的区域，健康时高光成片
    cv2.ellipse(canvas, cere_c, (cere_r, max(3, int(cere_r * 0.75))), 0, 0, 360,
                (150, 200, 230), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cere_c[0] - 2, cere_c[1] - 2), max(2, cere_r // 3),
               (228, 242, 252), -1, cv2.LINE_AA)

    geom = {
        "subj_w": subj_w, "subj_h": subj_h,
        "body_c": body_c, "body_axes": body_axes,
        "head_c": head_c, "head_axes": head_axes,
        "eye_left": eye_left, "eye_right": eye_right, "eye_r": eye_r,
        "cere_c": cere_c, "cere_r": cere_r,
        "tail": tail,
    }
    return canvas, mask, geom


def _compose(background, canvas, mask):
    """把主体按掩码贴到背景上。"""
    out = background.copy()
    sel = mask.astype(bool)
    out[sel] = canvas[sel]
    return out


def make_healthy(seed: int):
    """生成一张健康态合成图，返回 (图像, 几何字典)。

    健康态的判据是各部位都干净：眼周与体色接近、蜡膜有整片高光、
    羽毛平滑。
    """
    rng = np.random.RandomState(seed)

    # 同一 seed 下背景、配色、主体尺寸与摆放都由此 rng 决定，重跑结果一致。
    # 背景：随机纯色加轻噪声，模拟不同拍摄环境
    bg = np.zeros((SYN_H, SYN_W, 3), np.uint8)
    bg[:] = (rng.randint(90, 190), rng.randint(90, 190), rng.randint(90, 190))
    noise = rng.normal(0, 6, (SYN_H, SYN_W, 3))
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    body_color, _ = _bird_colors(rng)

    # 主体尺寸留出边距，避免贴边导致定位启发式失效
    subj_w = int(rng.randint(180, 240))
    subj_h = int(rng.randint(230, 300))
    if subj_w > SYN_W - 40:
        subj_w = SYN_W - 40
    if subj_h > SYN_H - 40:
        subj_h = SYN_H - 40

    canvas, mask, geom = _render_bird(rng, subj_w, subj_h, body_color, seed)

    # 随机摆放，但保证四周留边
    x0 = int(rng.randint(20, SYN_W - subj_w - 20))
    y0 = int(rng.randint(20, SYN_H - subj_h - 20))

    full_canvas = np.zeros((SYN_H, SYN_W, 3), np.uint8)
    full_mask = np.zeros((SYN_H, SYN_W), np.uint8)
    full_canvas[y0:y0 + subj_h, x0:x0 + subj_w] = canvas
    full_mask[y0:y0 + subj_h, x0:x0 + subj_w] = mask

    img = _compose(bg, full_canvas, full_mask)

    # 主体框左上角在整图中的偏移写回几何，异常绘制时用它换算整图坐标。
    geom["offset"] = (x0, y0)
    return img, geom


def make_abnormal(seed: int, kind: str = None):
    """生成一张异常态合成图，返回 (图像, 部位名)。

    异常按三个部位分别施加，与 M1 的可解释指标对应：
      eye    —— 眼周红斑，对应 eye_redness
      cere   —— 蜡膜高光碎裂、颜色斑驳，对应 cere_highlight_ratio 与 cere_sat_std
      plumage—— 羽毛纹理加剧，对应羽毛边缘强度指标

    关键点：异常必须画在 make_healthy 返回的同一份几何上。早先的写法用
    另一个随机种子重算了一遍鸟体位置，结果斑块画到了鸟身之外，
    指标自然测不出差异——这类错误在数值上表现为「AUC 接近 0.5」，
    很容易被误读成「方法无效」，实际是数据生成有 bug。
    """
    rng = np.random.RandomState(seed)
    img, geom = make_healthy(seed + 100003)

    # 异常只在这只基础鸟的几何上作画，同一 seed 的基础鸟体固定。
    # 待确认：+100003 与 build_synthetic 中的 +7000 均为硬编码种子偏移，
    # 注释未说明取值依据；从效果看它们只是错开各批样本的随机流。
    kinds = ["eye", "cere", "plumage"]
    # 未显式指定 kind 时随机抽一种；build_synthetic 总是轮转传入 kind。
    if kind is None:
        kind = kinds[rng.randint(0, len(kinds))]

    ox, oy = geom["offset"]

    def shifted(pt):
        """把主体画布内的坐标平移到整图坐标。

        参数：
            pt: 主体画布坐标系下的 (x, y)。

        返回：
            整图坐标系下的 (x, y)。
        """
        return pt[0] + ox, pt[1] + oy

    if kind == "eye":
        # 眼周红斑：半径明显大于眼睛本身，颜色向红偏移。
        # 红度是 Lab 的 a* 通道，BGR 里加大 R、降低 G/B 即可推高 a*。
        #
        # 这里刻意只对眼周局部做模糊，而不是整张图 GaussianBlur：
        # 早先对全图模糊，等于把羽毛纹理也一并抹平，导致 plumage_lap_var
        # 在眼周异常组上反而大幅下降（实测 z = -2.68、类别内 AUC = 0.000）。
        # 这种「为了造 A 类异常却污染了 B 类指标」的写法，会让指标之间
        # 互相干扰，最终谁也测不准。
        for center in (geom["eye_left"], geom["eye_right"]):
            c = shifted(center)
            r = max(8, int(geom["eye_r"] * 2.6))

            # 取局部区域做模糊后回贴，边界用圆形掩码软过渡
            pad = r + 4
            x1 = max(0, c[0] - pad)
            y1 = max(0, c[1] - pad)
            x2 = min(SYN_W, c[0] + pad)
            y2 = min(SYN_H, c[1] + pad)
            # 裁剪窗口完全落在画布外（x/y 任一维退化为空）时跳过该眼，避免对空数组做模糊。
            if x2 <= x1 or y2 <= y1:
                continue

            patch = img[y1:y2, x1:x2].copy()
            # patch 是整图切片，绘制前要把圆心换算成切片内的局部坐标。
            cv2.circle(patch, (c[0] - x1, c[1] - y1), r, (60, 80, 225), -1, cv2.LINE_AA)
            patch = cv2.GaussianBlur(patch, (5, 5), 0)
            img[y1:y2, x1:x2] = patch

            # 保留眼珠本身，避免把眼睛整个盖住
            cv2.circle(img, c, geom["eye_r"], (25, 25, 25), -1, cv2.LINE_AA)

    elif kind == "cere":
        # 蜡膜结痂：先压低整体亮度打散高光，再叠随机色斑提高饱和度离散度
        c = shifted(geom["cere_c"])
        r = max(6, int(geom["cere_r"] * 1.2))
        cv2.circle(img, c, r, (110, 150, 175), -1, cv2.LINE_AA)
        # 在半径 r 的圆内按极坐标撒 14 个 1~2 px 的随机色斑，模拟结痂的斑驳颜色。
        for _ in range(14):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0, r)
            px = int(c[0] + rad * np.cos(ang))
            py = int(c[1] + rad * np.sin(ang))
            cv2.circle(img, (px, py), int(rng.randint(1, 3)),
                       (int(rng.randint(40, 220)), int(rng.randint(40, 220)),
                        int(rng.randint(40, 220))), -1)

    elif kind == "plumage":
        # 羽毛蓬乱：只在躯干与尾羽范围内叠加高频强纹理
        region = np.zeros((SYN_H, SYN_W), np.uint8)
        cv2.ellipse(region, shifted(geom["body_c"]), geom["body_axes"],
                    0, 0, 360, 255, -1)
        # geom["tail"] 存的是主体画布坐标，补上整图偏移后才能落在正确位置。
        cv2.fillPoly(region, [geom["tail"] + np.array([ox, oy])], 255)
        rough = rng.normal(0, 30, (SYN_H, SYN_W, 3))
        rough_img = np.clip(img.astype(np.float32) + rough, 0, 255).astype(np.uint8)
        sel = region.astype(bool)
        img[sel] = rough_img[sel]

    return img, kind


# ---------------------------------------------------------------- 合成集构建


def build_synthetic(force: bool = False, verbose: bool = True) -> list:
    """生成受控验证集，返回记录列表。

    健康样本与异常样本分开存放，文件名里带序号，便于人工抽查。
    已存在且未指定 force 时跳过，避免每次运行都重画一百多张图。
    """
    out_root = C.DEMO_DIR
    healthy_dir = os.path.join(out_root, "healthy")
    abnormal_dir = os.path.join(out_root, "abnormal")
    common.ensure_dirs(healthy_dir, abnormal_dir)

    records = []

    # 健康样本。make_healthy 现在返回 (图像, 几何)，几何含各部位的真实像素
    # 位置，供异常绘制复用；这里只需要图像。
    for i in range(C.DEMO_HEALTHY):
        name = "health_%03d.png" % i
        path = os.path.join(healthy_dir, name)
        # 文件已存在且未 force 时跳过重画，但记录照常写入，保证 manifest 与目录一致。
        if force or not os.path.exists(path):
            img, _geom = make_healthy(C.SEED + i)
            imio.imwrite(path, img)
        records.append({
            "path": imio.to_relative(path, C.ROOT),
            "layer": C.LAYER_DEMO,
            "label": "healthy",
            "source": "SYNTHETIC",
            "parts": [],
            "session": "syn_healthy",
            "available": True,
        })

    # 异常样本，三种部位轮流施加，保证每类都有足够样本
    kinds = ["eye", "cere", "plumage"]
    # 按序号对三类部位取模轮转，使三类样本数量尽量均衡。
    for i in range(C.DEMO_ABNORMAL):
        kind = kinds[i % len(kinds)]
        name = "abn_%03d_%s.png" % (i, kind)
        path = os.path.join(abnormal_dir, name)
        if force or not os.path.exists(path):
            img, _ = make_abnormal(C.SEED + 7000 + i, kind)
            imio.imwrite(path, img)
        records.append({
            "path": imio.to_relative(path, C.ROOT),
            "layer": C.LAYER_DEMO,
            "label": "abnormal",
            "source": "SYNTHETIC",
            "parts": [kind],
            "session": "syn_abn_%s" % kind,
            "available": True,
        })

    if verbose:
        con.ok("合成验证集：健康 %d 张，异常 %d 张（受控生成，不作真实性能结论）"
               % (C.DEMO_HEALTHY, C.DEMO_ABNORMAL))
    return records


# ---------------------------------------------------------------- 真实数据扫描


def scan_real_layer(layer: str, verbose: bool = True) -> list:
    """扫描某一层的真实数据目录，生成记录。

    约定 D3 的目录结构为 <layer>/healthy 与 <layer>/abnormal，
    标签从父目录名推断。这样采集时只需按状态分文件夹存放，不必额外维护标签文件。
    """
    base = C.LAYER_DIRS.get(layer)
    records = []
    if not base or not os.path.isdir(base):
        return records

    found_any = False
    # 只认这三个标签子目录，标签直接取自目录名；其他名称的子目录不会被扫描。
    for label in ("healthy", "abnormal", "uncertain"):
        sub = os.path.join(base, label)
        if not os.path.isdir(sub):
            continue
        imgs = imio.list_images(sub)
        if imgs:
            found_any = True
        for p in imgs:
            # 同一目录下的图片共享会话键：取所在目录路径的稳定哈希。
            records.append({
                "path": imio.to_relative(p, C.ROOT),
                "layer": layer,
                "label": label,
                "source": "REAL",
                "parts": [],
                "session": common.stable_hash(os.path.dirname(p), 8),
                "available": True,
            })

    if verbose and found_any:
        con.ok("%s（%s）扫描到 %d 张" % (layer, C.LAYER_LABELS.get(layer, layer), len(records)))
    return records


def scan_real_parrots(verbose: bool = True) -> list:
    """扫描 data/鹦鹉照片 下的真实鹦鹉照片，一律视为健康态。

    这批照片是项目里唯一的真实本物种数据，用途与合成数据完全不同：
    合成数据验证管线，真实照片用来标定参考分布与评估误报率。

    为什么全部标 healthy：这批照片由拍摄者确认均为健康个体。若日后补入病鸟
    照片，按同一约定改为放进 data/raw/D3/abnormal/ 即可，本函数不需要改。

    按文件名的前缀分组为「拍摄会话」。同名前缀通常来自同一次批量导出，
    同一次拍摄的相似帧若被分到标定集与评估集两侧，指标会虚高；
    以会话为单位切分可以避免这个问题。
    """
    base = os.path.join(C.DATA_DIR, "鹦鹉照片")
    records = []
    if not os.path.isdir(base):
        return records

    for p in imio.list_images(base):
        name = os.path.splitext(os.path.basename(p))[0]
        # 取文件名前 8 个字符作为会话键：导出工具常以时间戳或哈希前缀命名，
        # 同批次的文件前缀高度相似。取不到就退化为整个目录一个会话。
        session = name[:8] if len(name) >= 8 else "misc"
        # 待确认：模块代码目前没有读取 session 字段做数据切分，该字段只在 manifest 中留存。
        # 显式写入 channel=posture，下游 M0/M1 靠该字段把体态图与粪便图分开。
        records.append({
            "path": imio.to_relative(p, C.ROOT),
            "layer": C.LAYER_D3,
            "label": "healthy",
            "source": "REAL",
            "parts": [],
            "session": "parrot_" + session,
            "channel": "posture",
            "available": True,
        })

    if verbose and records:
        n_sess = len({r["session"] for r in records})
        con.ok("真实鹦鹉照片 %d 张，归入 %d 个拍摄会话" % (len(records), n_sess))
    return records


def scan_droppings(verbose: bool = True) -> list:
    """扫描粪便图像。两个来源分工明确：

    - data/raw/D2/：家禽粪便公开数据集，用于训练粪便通道。这些图带真实
      病征标签（healthy / cocci / salmo / ncd），是通道的主要监督信号。
    - data/raw/D3/droppings/：自建鹦鹉粪便图。当前为空——拍摄者无法提供。
      一旦补入，用于本物种的域适配与验证。

    需要说明的局限：没有鹦鹉粪便图时，粪便通道是一个纯家禽域模型，
    它输出的只能解释为「粪便形态偏离正常的程度」，不能解释为具体病症。
    鹦鹉的粪便异常成因（多尿、肝病致尿酸变绿、未消化种子）与鸡的完全不同，
    这个限制会写进报告与界面提示。
    """
    records = []

    # 家禽粪便公开数据集
    d2 = C.LAYER_DIRS.get(C.LAYER_D2)
    if d2 and os.path.isdir(d2):
        # 公开集按病征分目录存放，这里只识别这四个标签目录。
        for label in ("healthy", "cocci", "salmo", "ncd"):
            sub = os.path.join(d2, label)
            if not os.path.isdir(sub):
                continue
            for p in imio.list_images(sub):
                records.append({
                    "path": imio.to_relative(p, C.ROOT),
                    "layer": C.LAYER_D2,
                    "label": label,
                    "source": "REAL",
                    "domain": "poultry",
                    "parts": [],
                    "session": "poultry_" + label,
                    "channel": "dropping",
                    "available": True,
                })

    # 自建鹦鹉粪便图（当前预期为空）
    # 待确认：本函数 docstring 写自建鹦鹉粪便图位于 data/raw/D3/droppings/，
    # 但这里实际扫描 data/鹦鹉粪便，两处路径约定不一致，需确认以哪个为准。
    own = os.path.join(C.DATA_DIR, "鹦鹉粪便")
    if os.path.isdir(own):
        for p in imio.list_images(own):
            # 待确认：自建样本一律标 healthy；日后若补入病鸟图，标签约定尚未定义。
            records.append({
                "path": imio.to_relative(p, C.ROOT),
                "layer": C.LAYER_D3,
                "label": "healthy",
                "source": "REAL",
                "domain": "parrot",
                "parts": [],
                "session": "parrot_drop",
                "channel": "dropping",
                "available": True,
            })

    if verbose:
        n_poultry = sum(1 for r in records if r.get("domain") == "poultry")
        n_parrot = len(records) - n_poultry
        if records:
            con.ok("粪便通道：家禽 %d 张，自建鹦鹉 %d 张" % (n_poultry, n_parrot))
            if n_parrot == 0:
                con.warn("没有自建鹦鹉粪便图，粪便通道为纯家禽域模型，"
                         "无法做本物种验证")
            if n_poultry == 0:
                con.warn("家禽粪便数据未就位，M5 通道将无法训练")
    return records


def scan_cub(layer: str, verbose: bool = True) -> list:
    """扫描 CUB-200-2011 的目录结构。

    CUB 的官方结构是 images/ 下 200 个种类子目录，标注文件为
    images.txt / image_class_labels.txt / train_test_split.txt / parts/。
    阶段一只做存在性统计，不做完整解析——完整解析放到阶段三与 M2、M3 一起做，
    避免现在就写一堆没有调用方的解析代码。
    """
    base = C.LAYER_DIRS.get(layer)
    records = []
    if not base or not os.path.isdir(base):
        return records

    images_dir = os.path.join(base, "images")
    if os.path.isdir(images_dir):
        for p in imio.list_images(images_dir):
            rel = os.path.relpath(p, images_dir)
            # 种类取相对 images/ 的第一级目录名；直接放在 images/ 根下的记为 unknown。
            species = rel.split(os.sep)[0] if os.sep in rel else "unknown"
            # CUB 没有健康/异常标签，这里标 unlabeled，类别名只保留在 species 字段。
            records.append({
                "path": imio.to_relative(p, C.ROOT),
                "layer": layer,
                "label": "unlabeled",
                "source": "REAL",
                "parts": [],
                "species": species,
                "session": species,
                "available": True,
            })

    if verbose and records:
        n_species = len({r.get("species") for r in records})
        con.ok("%s（%s）扫描到 %d 张，%d 个种类"
               % (layer, C.LAYER_LABELS.get(layer, layer), len(records), n_species))
    return records


# ---------------------------------------------------------------- 主流程


def build(force: bool = False, with_synthetic: bool = True, verbose: bool = True) -> dict:
    """构建 manifest.json。"""
    if verbose:
        con.section("数据集构建")

    records = []

    # 注意：各扫描函数只按目录结构与扩展名登记，available 一律写 True；
    # 扫描阶段不打开图片验证可解码，读取失败由下游 imio.imread 返回 None 后处理
    # （例如 M0 会把这样的图判为不可用）。
    # 真实体态照片（鹦鹉），这是本项目唯一的真实本物种数据
    records.extend(scan_real_parrots(verbose))

    # 粪便通道数据：家禽公开集 + 自建鹦鹉粪便（后者当前预期为空）
    records.extend(scan_droppings(verbose))

    # 真实数据优先；CUB 与 D3 目录结构保留扫描入口，为后续阶段做准备
    for layer in (C.LAYER_D1, C.LAYER_D3):
        if layer == C.LAYER_D1:
            records.extend(scan_cub(layer, verbose))
        else:
            records.extend(scan_real_layer(layer, verbose))

    # 去掉重复记录：scan_real_parrots 与 scan_real_layer 可能扫到同一批文件
    seen = set()
    unique = []
    # 去重键为 (path, label, channel) 三元组，三项都相同才算重复。
    # 待确认：scan_real_parrots 写 channel="posture"，scan_real_layer 不写 channel；
    # 若两者真扫到同一文件，三元组不同反而不会去重，与上一行注释的意图不符。
    for r in records:
        key = (r.get("path"), r.get("label"), r.get("channel"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    records = unique

    n_real = sum(1 for r in records if r.get("source") == "REAL")

    # 真实数据不足时补上合成集，保证阶段一能跑
    if with_synthetic and n_real == 0:
        records.extend(build_synthetic(force, verbose))
    elif with_synthetic:
        if verbose:
            con.info("已检测到 %d 张真实数据，合成验证集仅在回归测试时使用" % n_real)
    elif verbose and n_real == 0:
        con.warn("未生成合成集，且没有真实数据，后续模块将无输入可用")

    # 统计
    stats = {}
    for r in records:
        key = (r.get("layer"), r.get("label"), r.get("source"))
        stats.setdefault(key, 0)
        stats[key] += 1

    manifest = {
        "version": "1.0",
        # 待确认：created 存的是记录条数的 SHA-256 前 8 位，不是日期时间；
        # 字段名容易被当作创建时间，下游若使用需先核对含义。
        "created": common.stable_hash(str(len(records)), 8),
        "n_records": len(records),
        "n_real": n_real,
        "n_synthetic": len(records) - n_real,
        "synthetic_only": n_real == 0,
        "stats": [
            {"layer": k[0], "label": k[1], "source": k[2], "count": v}
            for k, v in sorted(stats.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
        ],
        "records": records,
    }
    common.write_json(C.MANIFEST, manifest)

    if verbose:
        con.ok("manifest.json 已写入，共 %d 条记录" % len(records))
        con.table(
            ["层级", "标签", "来源", "数量"],
            [[s["layer"], s["label"], s["source"], common.fmt(s["count"])] for s in manifest["stats"]],
            aligns=["left", "left", "left", "right"],
        )
        if manifest["synthetic_only"]:
            con.warn("当前仅有受控合成数据：指标只证明管线连通，不构成真实世界的性能结论")
        con.muted("提示：阶段二把真实照片按 layer/healthy 与 layer/abnormal 放好后重跑本脚本即可")

    return manifest


def main(argv=None) -> int:
    """命令行入口：解析参数后调用 build()，正常完成时返回 0。

    参数：
        argv: 待解析的参数列表；缺省时由 argparse 使用 sys.argv[1:]。

    返回：
        进程退出码，正常路径固定为 0；参数错误由 argparse 抛出 SystemExit。
    """
    parser = argparse.ArgumentParser(
        description="构建 ParrotLens 数据索引，并在无真实数据时生成受控验证集")
    parser.add_argument("--only-real", action="store_true",
                        help="只扫描真实数据，不生成合成验证集")
    parser.add_argument("--force", action="store_true",
                        help="强制重新生成合成验证集")
    args = parser.parse_args(argv)

    con.setup_stdio()
    con.title("ParrotLens 数据集构建")
    build(force=args.force, with_synthetic=not args.only_real)
    return 0


if __name__ == "__main__":
    sys.exit(main())
