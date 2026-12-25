# -*- coding: utf-8 -*-
"""M0 图像预处理。

预处理在本项目里不是装饰性的美化步骤，它承担一个具体职责：把不同手机、
不同光照下拍到的照片，拉到同一个可比尺度上。因为 M1 的所有指标都是绝对
数值（红度、饱和度、方差），若不先做白平衡与对比度归一化，同一只健康鹦鹉
在暖光与冷光下会给出差异明显的红度值，指标就失去了判别力。

四步的顺序是有讲究的，不能随意调换：
1. 灰度世界白平衡 —— 必须在对比度增强之前，否则 CLAHE 会把偏色一起放大；
2. 转 Lab 空间做 CLAHE —— 只在亮度通道 L 上做，避免改变色度；
3. 双边滤波去噪 —— 放在增强之后，用来抑制 CLAHE 放大的噪声；
4. 输出多色彩空间视图 —— 供 M1 分别取用，避免重复转换。
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio


# ---------------------------------------------------------------- 基本步骤


def white_balance_gray_world(bgr, strength: float = 1.0):
    """灰度世界白平衡。

    假设整幅图的平均颜色应当是灰色的，则各通道均值之间的偏差就是光源偏色。
    这个假设在鹦鹉照片上基本成立：羽毛颜色多样，平均下来接近中性。

    strength 在 0~1 之间控制校正强度，1.0 为完全校正。保留可调是为了应对
    本身就有大面积单色背景的照片——比如整张图都是绿色笼子，此时完全校正
    反而会把鸟的绿色也拉灰。
    """
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    gray = float(means.mean())
    if gray <= 1e-6:
        return bgr.copy()

    # 增益 = 灰色目标 / 各通道均值；means 用 1e-6 兜底，防止暗图除零。
    gain = gray / np.maximum(means, 1e-6)
    gain = 1.0 + (gain - 1.0) * float(np.clip(strength, 0.0, 1.0))
    out = img * gain.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_on_lab(bgr, clip: float = 2.0, tile: int = 8):
    """在 Lab 的亮度通道上做 CLAHE。

    只在 L 通道上做，是因为 a* 与 b* 承载的是色度信息，而 M1 的眼周红度
    正是取 a* 通道的均值。若把 CLAHE 施加到色度通道，红度指标就会随着
    增强参数漂移，指标也就没法跨图比较了。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    # tile 是网格数（tileGridSize 的边长），不是以像素计的块大小。
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge([l_eq, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def denoise(bgr, d: int = 5):
    """双边滤波去噪。

    选双边而不是高斯，原因是高斯会把羽毛的细纹理一起抹平，而
    「羽毛边缘粗糙度」本身就是 M1 的判据之一。双边滤波保留边缘，
    只压平颜色相近的邻域，正好符合需要。
    """
    return cv2.bilateralFilter(bgr, int(d), 45, 45)


def prepare(bgr, max_side: int = None,
            wb_strength: float = None,
            clahe_clip: float = None,
            clahe_tile: int = None,
            do_denoise: bool = True):
    """完整预处理管线，返回 (处理后图像, 中间结果字典)。

    中间结果一并返回，是为了让可视化模块能给出「原图 / 白平衡后 / 增强后」
    的对照，这正是 V8 可解释性要求的一部分。
    """
    # 以 None 表示沿用 config 默认值，调用方只需覆写关心的参数。
    max_side = C.PREP_MAX_SIDE if max_side is None else max_side
    wb_strength = C.M0_WB_STRENGTH if wb_strength is None else wb_strength
    clahe_clip = C.M0_CLAHE_CLIP if clahe_clip is None else clahe_clip
    clahe_tile = C.M0_CLAHE_TILE if clahe_tile is None else clahe_tile

    if bgr is None:
        # 读图失败时返回空结果而不是抛异常，批处理据此跳过该图。
        return None, {}

    # 先统一最大边尺寸，再按白平衡 → CLAHE → 去噪的顺序执行；顺序原因见模块文档。
    resized = imio.resize_max_side(bgr, max_side)
    wb = white_balance_gray_world(resized, wb_strength)
    enhanced = clahe_on_lab(wb, clahe_clip, clahe_tile)
    final = denoise(enhanced) if do_denoise else enhanced

    # 视图基于最终图生成，与指标计算输入保持同一口径。
    views = build_views(final)
    return final, {
        "resized": resized,
        "white_balanced": wb,
        "enhanced": enhanced,
        "views": views,
        "size": (int(final.shape[1]), int(final.shape[0])),
    }


def build_views(bgr):
    """一次性生成 M1 需要的各色彩空间视图。

    重复调用 cvtColor 的开销不算大，但代码里到处写 cvtColor 会让「到底用了
    哪个空间」散落各处，指标口径就难以核对。集中在这里生成，M1 只负责读。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        "bgr": bgr,
        "lab": lab,
        "hsv": hsv,
        "gray": gray,
        # OpenCV 的 Lab 是压缩到 0~255 的 8 位表示，a* 的中性点约在 128。
        # 这里单独抽出通道，免得调用方记错索引。
        "L": lab[:, :, 0],
        "a": lab[:, :, 1],
        "b": lab[:, :, 2],
        "H": hsv[:, :, 0],
        "S": hsv[:, :, 1],
        "V": hsv[:, :, 2],
    }


# ---------------------------------------------------------------- 质量检查


def image_quality(bgr) -> dict:
    """对输入图做基本质量评估。

    这一步的目的是在给出结论之前先判断「这张图配不配得到结论」。一张严重
    过曝、过暗或严重失焦的照片，任何指标都不可信，此时应当明确拒绝判定，
    而不是硬给一个看似正常的分数。
    """
    # 质量判据是拒绝式而非扣分式：任一问题成立就标记不可用。
    if bgr is None:
        return {"usable": False, "reason": "图像读取失败"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    # 拉普拉斯方差衡量边缘能量，数值低说明失焦或被过度平滑。
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = gray.shape[:2]

    # 所有问题先收集再拼接，便于一次读出全部不合格原因。
    problems = []
    if mean_v < 25:
        problems.append("整体过暗（均值 %.1f）" % mean_v)
    if mean_v > 235:
        problems.append("整体过曝（均值 %.1f）" % mean_v)
    if lap_var < 12:
        problems.append("严重失焦或过度平滑（拉普拉斯方差 %.1f）" % lap_var)
    if min(h, w) < 96:
        problems.append("分辨率过低（%dx%d）" % (w, h))
    if std_v < 8:
        problems.append("对比度极低（标准差 %.1f）" % std_v)

    return {
        "usable": len(problems) == 0,
        "reason": "；".join(problems) if problems else "质量合格",
        "brightness_mean": mean_v,
        "contrast_std": std_v,
        "sharpness_lap_var": lap_var,
        "width": int(w),
        "height": int(h),
    }


# ---------------------------------------------------------------- 批处理


def run(paths=None, save_vis: bool = True, verbose: bool = True) -> dict:
    """对给定图片跑一遍预处理，返回汇总结果。

    paths 为空时自动读取 manifest 中标记为可用的图片。阶段一允许传入 DEMO
    层的合成数据，这样在真实数据尚未到位时也能验证管线是否通。
    """
    manifest = common.read_json(C.MANIFEST, default={}) or {}
    records = manifest.get("records", [])

    if paths is None:
        # 只取**体态通道**的记录，不碰粪便通道。
        #
        # 这一步是修一个真 bug 时加的。D2 数据接入后，manifest 从 97 条
        # 变成 8164 条，M0 不加区分地全量预处理，耗时从 2 秒涨到 41 秒，
        # 全流程直接超出 V2 的 5 分钟约束。
        # 更重要的是语义上就不该跑：M0 的白平衡、CLAHE、去噪是为体态照片
        # 的指标计算服务的，粪便图有自己的分割与特征链路（M5 内部自己做预处理），
        # 在 M0 里再处理一遍既浪费时间，也会让「合格率」这个指标混进两种图像，
        # 失去含义。
        paths = [os.path.join(C.ROOT, r["path"]) for r in records
                 if r.get("available", True)
                 and r.get("channel", C.CHANNEL_POSTURE) == C.CHANNEL_POSTURE]
    # 传入路径和 manifest 记录都可能是已失效的旧路径，先剔除不存在的文件。
    paths = [p for p in paths if os.path.exists(p)]

    if verbose:
        con.section("预处理")
        con.info("待处理图片 %d 张" % len(paths))

    results = []
    usable_count = 0
    for p in paths:
        bgr = imio.imread(p)
        proc, mid = prepare(bgr)
        # 质量检查作用在预处理结果上，与后续指标所用图像一致。
        q = image_quality(proc)
        if q["usable"]:
            usable_count += 1

        # 记录里只保留相对路径、质量与最终尺寸，不把图像本体放进汇总。
        rec = {
            "path": imio.to_relative(p, C.ROOT),
            "quality": q,
            "size": mid.get("size"),
        }
        results.append(rec)

        if save_vis and proc is not None:
            # 按路径哈希命名写 PNG；同名文件会被覆盖。
            name = common.stable_hash(rec["path"], 10) + ".png"
            imio.imwrite(os.path.join(C.VIS_DIR, "m0", name), proc)

    # 空输入时 usable_ratio 固定为 0.0 避免除零；n_images=0 可与「有图但全不合格」区分。
    summary = {
        "module": "m0",
        "n_images": len(paths),
        "n_usable": usable_count,
        "usable_ratio": (usable_count / len(paths)) if paths else 0.0,
        "results": results,
    }

    if verbose:
        if paths:
            con.ok("完成 %d 张，质量合格 %d 张（%s）"
                   % (len(paths), usable_count, common.pct(summary["usable_ratio"])))
        else:
            con.warn("没有可处理的图片，请先准备数据")

    return summary


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M0 图像预处理 · 单独运行")
    out = run()
    con.info("可用率 %s" % common.pct(out["usable_ratio"]))
