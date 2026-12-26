# -*- coding: utf-8 -*-
"""
M0 图像预处理：把照片统一到可比较的尺度。

预处理在本项目里不是装饰性的美化步骤，它承担一个具体职责：把不同手机、不同光照下拍到的照片，拉到同一个可比尺度上。因为 M1 的所有指标都是绝对数值（红度、饱和度、方差），若不先做白平衡与对比度归一化，同一只健康鹦鹉在暖光与冷光下会给出差异明显的红度值，指标就失去了判别力。

四步的顺序是有讲究的，不能随意调换：
1. 灰度世界白平衡 —— 必须在对比度增强之前，否则 CLAHE（一种自适应局部对比度增强算法）会把偏色一起放大；
2. 转 Lab 色彩空间做 CLAHE —— Lab 是把颜色拆成亮度通道 L 和两个色度通道的表示方式，只在亮度通道 L 上做增强，避免改变色度；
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
    """
    灰度世界白平衡。

    这个方法的基本假设是：整幅图的平均颜色应该是灰色的（即 RGB 三个通道的均值差不多相等）。如果某个通道的均值明显偏高或偏低，说明光源有偏色，需要校正回来。这个假设用在鹦鹉照片上基本成立，因为羽毛颜色种类多，平均下来接近中性灰。

    strength 参数在 0~1 之间控制校正的强度，1.0 表示完全校正。之所以保留可调，是为了应对照片本身就有大面积单色背景的情况——比如整张图都是绿色笼子，此时如果做完全校正，反而会把鸟身上的绿色也拉成灰色，所以可以适当降低校正力度。
    """
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    gray = float(means.mean())
    if gray <= 1e-6:
        return bgr.copy()

    # 增益 = 灰色目标值 / 各通道均值；means 用 1e-6（一个极小正数）兜底，防止整张图全黑时均值为零导致除零错误。
    gain = gray / np.maximum(means, 1e-6)
    gain = 1.0 + (gain - 1.0) * float(np.clip(strength, 0.0, 1.0))
    out = img * gain.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_on_lab(bgr, clip: float = 2.0, tile: int = 8):
    """
    在 Lab 色彩空间的亮度通道上做 CLAHE。

    只在 L 通道上做增强，是因为 a* 和 b* 这两个通道承载的是颜色信息，而 M1 计算眼周红度指标时正是取 a* 通道的均值。如果对色度通道也做 CLAHE 增强，红度的数值就会随着增强参数的不同而变化，这样指标就没法在不同照片之间做比较了。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    # tile 是网格数（即 tileGridSize 的边长），表示把图像划分成多少格，不是以像素为单位的块大小。
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge([l_eq, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def denoise(bgr, d: int = 5):
    """
    双边滤波去噪。

    这里选双边滤波而不是更常见的高斯滤波，原因是高斯滤波会把羽毛的细小纹理一起抹平，而"羽毛边缘粗糙度"本身就是 M1 用来判断异常的指标之一。双边滤波在平滑时只混合颜色相近的像素，能保留住边缘细节，正好满足既去噪又不破坏纹理的需求。
    """
    return cv2.bilateralFilter(bgr, int(d), 45, 45)


def prepare(bgr, max_side: int = None,
            wb_strength: float = None,
            clahe_clip: float = None,
            clahe_tile: int = None,
            do_denoise: bool = True):
    """
    完整预处理管线，返回 (处理后图像, 中间结果字典)。

    中间结果一并返回，是为了让可视化模块能给出「原图 / 白平衡后 / 增强后」的对照，这正是 V8 可解释性要求的一部分。
    """
    # 用 None 表示沿用 config 里的默认值，这样调用方只需要传入自己关心的参数，其余不用管。
    max_side = C.PREP_MAX_SIDE if max_side is None else max_side
    wb_strength = C.M0_WB_STRENGTH if wb_strength is None else wb_strength
    clahe_clip = C.M0_CLAHE_CLIP if clahe_clip is None else clahe_clip
    clahe_tile = C.M0_CLAHE_TILE if clahe_tile is None else clahe_tile

    if bgr is None:
        # 读图失败时返回空结果（None 和空字典）而不是抛出异常，这样批处理流程可以根据返回值跳过这张图继续处理下一张。
        return None, {}

    # 先把图像的最大边统一到指定尺寸，然后按白平衡 → CLAHE → 去噪的顺序依次执行；为什么是这个顺序，原因见模块开头的文档说明。
    resized = imio.resize_max_side(bgr, max_side)
    wb = white_balance_gray_world(resized, wb_strength)
    enhanced = clahe_on_lab(wb, clahe_clip, clahe_tile)
    final = denoise(enhanced) if do_denoise else enhanced

    # 视图基于最终处理后的图像生成，和 M1 计算指标时的输入保持同一口径，确保看到的是同一张图。
    views = build_views(final)
    return final, {
        "resized": resized,
        "white_balanced": wb,
        "enhanced": enhanced,
        "views": views,
        "size": (int(final.shape[1]), int(final.shape[0])),
    }


def build_views(bgr):
    """
    一次性生成 M1 所需要的各种色彩空间的视图。这里涉及四种常见色彩空间：BGR 是 OpenCV 默认的蓝-绿-红通道顺序；Lab 把亮度和颜色分开；HSV 用色调、饱和度、明度描述颜色；gray 是只保留明暗的灰度图。

    虽然单独调用 cvtColor 做转换的开销不算大，但如果代码里到处都写 cvtColor，"到底用的是哪个色彩空间"这个信息就散落在各处，指标的计算口径就很难核对。集中在这里统一生成，M1 只需要从字典里读取对应的通道就行。
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        "bgr": bgr,
        "lab": lab,
        "hsv": hsv,
        "gray": gray,
        # OpenCV 里的 Lab 色彩空间是把数值压缩到 0~255 范围的 8 位整数表示，a* 通道的中性点大约在 128（不是标准的 0）。这里单独把各通道抽出来，免得调用方记错数组索引。
        "L": lab[:, :, 0],
        "a": lab[:, :, 1],
        "b": lab[:, :, 2],
        "H": hsv[:, :, 0],
        "S": hsv[:, :, 1],
        "V": hsv[:, :, 2],
    }


# ---------------------------------------------------------------- 质量检查


def image_quality(bgr) -> dict:
    """
    对输入图像做基本的图片质量评估。

    这一步的目的是在给出检测结论之前，先判断"这张图有没有资格得到结论"。一张严重过曝、过暗或者严重失焦的照片，上面算出的任何指标都不可信，这时候应该明确拒绝给出判定结果，而不是硬凑一个看起来正常的分数来误导使用者。
    """
    # 质量判据采用的是"拒绝式"而非"扣分式"：只要发现任何一个问题成立，就直接标记这张图不可用，不做加权打分。
    if bgr is None:
        return {"usable": False, "reason": "图像读取失败"}

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_v = float(gray.mean())
    std_v = float(gray.std())
    # 拉普拉斯方差（对灰度图做拉普拉斯运算后取方差）用来衡量图像的边缘能量，数值低说明图像失焦或者被过度平滑了。
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = gray.shape[:2]

    # 所有检测到的问题先收集到列表里再拼接成完整的描述，这样使用者可以一次性看到这张图全部不合格的原因。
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
    """
    对给定的图片逐一执行预处理，返回汇总结果。

    paths 参数为空时，会自动读取 manifest（一个记录所有待处理图片路径及其状态的清单文件）中标记为可用的图片。在项目阶段一，允许传入 DEMO 层的合成数据，这样在真实照片还没有到位的情况下，也能先验证整条预处理管线是否跑得通。
    """
    manifest = common.read_json(C.MANIFEST, default={}) or {}
    records = manifest.get("records", [])

    if paths is None:
        # 只取体态通道（channel 字段标记为体态的记录）来处理，跳过粪便通道的记录。
        #
        # 这一步是在修复一个真实 bug 时加上的。接入 D2 数据后，manifest（记录所有图片路径与元信息的清单文件）从 97 条暴增到 8164 条，M0 如果不加区分地全量预处理，耗时就从 2 秒涨到 41 秒，整个流程直接超出 V2 规定的 5 分钟上限。更重要的是，语义上本来就不该对粪便图做这件事：M0 里的白平衡（校正图像色偏）、CLAHE（对比度增强算法）和去噪都是为体态照片的指标计算服务的；粪便图有自己独立的分割与特征提取流程（在 M5 内部自行完成预处理），如果在 M0 里再跑一遍，既浪费时间，也会让"合格率"这个指标把两种不同图像混在一起统计，失去原本的含义。
        paths = [os.path.join(C.ROOT, r["path"]) for r in records
                 if r.get("available", True)
                 and r.get("channel", C.CHANNEL_POSTURE) == C.CHANNEL_POSTURE]
    # 传入的路径列表和 manifest 记录里都可能存在已经失效的旧路径，所以先用 os.path.exists 检查文件是否还在磁盘上，把不存在的条目剔除掉，避免后续读取时报错。
    paths = [p for p in paths if os.path.exists(p)]

    if verbose:
        con.section("预处理")
        con.info("待处理图片 %d 张" % len(paths))

    results = []
    usable_count = 0
    for p in paths:
        bgr = imio.imread(p)
        proc, mid = prepare(bgr)
        # 质量检查作用在预处理之后的结果上，这样评估用的图像和后续指标计算所用的图像是同一张，保证一致性。
        q = image_quality(proc)
        if q["usable"]:
            usable_count += 1

        # 汇总记录里只保留相对路径、质量分数和最终尺寸这些轻量信息，不把图像本体（像素数据）放进汇总结构，以控制输出体积。
        rec = {
            "path": imio.to_relative(p, C.ROOT),
            "quality": q,
            "size": mid.get("size"),
        }
        results.append(rec)

        if save_vis and proc is not None:
            # 用路径字符串的哈希值作为文件名来保存 PNG 图片；如果两条路径恰好产生相同的哈希名，后写入的文件会覆盖先前的文件。
            name = common.stable_hash(rec["path"], 10) + ".png"
            imio.imwrite(os.path.join(C.VIS_DIR, "m0", name), proc)

    # 当输入为空（没有任何可用图像）时，usable_ratio 固定写为 0.0，避免除以零出错；同时 n_images=0 这个值可以和"有图但全部不合格"的情况区分开来——后者 n_images 大于 0 而 usable_ratio 为 0。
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
