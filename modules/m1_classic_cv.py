# -*- coding: utf-8 -*-
"""
M1 传统视觉指标。

这个模块在整套系统里承担两个不可替代的作用。

第一，它是可解释性的来源。深度学习模型输出的概率只是一个数字，本身不能当作证据；而本模块给出的结论长这样："眼周 a* 通道的 95 分位数是 148.2，健康参考的同一分位数是 131.5"——a* 通道是 Lab 色彩空间中描述红绿色度的分量。这种表述可以直接写进报告，也能在答辩时指着图讲清楚。

第二，它是 M4（深度模型模块）的对照基线。如果深度模型在这几个手工指标上打不过传统方法，那说明数据量或训练策略有问题，而不是"深度学习就一定好"。这条对照关系是项目刻意保留的设计。

所有指标遵循一个共同原则：每个指标都要能用一句人话说清楚它在测什么，并且在健康样本上的分布应当相对稳定。凡是说不清物理含义的数值，一律不放进指标集。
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
from modules import m0_preprocess as m0
from utils import common, console as con, imio, metrics


# ---------------------------------------------------------------- 部位定位


def locate_subject(view: dict) -> tuple:
    """
    定位鹦鹉主体，返回 (x, y, w, h, confidence)，其中 x、y 是框左上角坐标，w、h 是框的宽高，confidence 是对这个定位结果的确信程度。

    优先使用 M2（预训练检测器模块）的检测器来定位，失败时才退回纯图像启发式方法。

    为什么要这样分层：在 97 张真实照片上实测，检测器的可用率是 92.8%，而纯图像启发式只有 58%。差距的根源不是参数调得不好，而是判断依据本身不同——"与背景颜色不同"这条规则无法区分鸟、笼子、栖木和人手，而训练过的检测器学到的是鸟的形状特征。因此默认走检测器，启发式只作为兜底；这样即使检测器因环境问题不可用，系统仍然能给出结果，只是置信度更低。

    返回值始终保持 (x, y, w, h, confidence) 的格式不变，因此下游代码无需区分结果是来自检测器还是启发式。
    """
    # 首选：M2 检测器
    try:
        from modules import m2_detector
        bgr = view["bgr"]
        det = m2_detector.detect(bgr)
        if det.get("ok"):
            # 本项目 analyze 传入的 view 图像已经按 PREP_MAX_SIDE（预处理最大边长）缩放过，detect 函数内部同尺度缩放不会改变实际尺寸，因此检测框的坐标可以直接用在 view 上。
            x, y, w, h = det["box"]
            conf = float(det["confidence"])
            # 检测器的置信度直接作为可用性判据，但需要做范围校验：框过小说明检到了远处的鸟，框过大说明把背景也框进去了。
            ph, pw = bgr.shape[:2]
            ratio = (w * h) / float(max(1, pw * ph))
            if ratio < 0.02:
                conf *= 0.3
            elif ratio > 0.95:
                conf *= 0.2
            return int(x), int(y), int(w), int(h), max(0.0, min(1.0, conf))
    except Exception:
        # 检测器不可用时（缺少权重文件、缺少 torch 库等）静默退回启发式方法，不在这里报错；因为本函数的调用方还在批量处理多张图片，如果在这里抛异常会中断整轮处理。
        pass

    return _locate_subject_heuristic(view)


def _locate_subject_heuristic(view: dict) -> tuple:
    """
    纯图像启发式的兜底定位方法。

    做法是把与图像边缘颜色差异明显的区域当作前景，通过阈值化后取最大连通域（即面积最大的连续像素块）来定位主体。实测可用率仅 58%，只在检测器不可用时才使用。

    保留它有两个价值：一是保证系统在缺少权重文件的环境下仍能运行；二是作为对照——报告里可以用检测器 92.8% 和启发式 58% 这两个数字说明"换方法带来了多少提升"。
    """
    bgr = view["bgr"]
    h, w = bgr.shape[:2]
    lab = view["lab"].astype(np.float32)

    # 用图像四边各 2 像素宽的边框像素作为背景样本，取中位数而非均值来计算背景色；中位数对异常值不敏感，少量杂物或高亮像素不至于把背景色带偏。
    border = np.concatenate([
        lab[0:2, :, :].reshape(-1, 3),
        lab[-2:, :, :].reshape(-1, 3),
        lab[:, 0:2, :].reshape(-1, 3),
        lab[:, -2:, :].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(border, axis=0)

    # 计算每个像素与背景色的 Lab 欧氏距离（Lab 色彩空间中两点之间的直线距离），距离越大说明颜色差异越明显、越像前景。
    dist = np.linalg.norm(lab - bg_color.reshape(1, 1, 3), axis=2)
    # 将距离值归一化到 0~255 范围：Otsu 阈值法要求输入是单通道 8 位图像，所以必须先做这一步转换。
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 用 Otsu 方法（一种自动根据图像像素分布选取最佳分割阈值的算法）确定距离阈值，再做闭运算填补前景内部的空洞、开运算去除孤立的噪点。
    _, mask = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 只保留外轮廓，并按面积取最大的连通域作为主体候选区域。
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, w, h, 0.0

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)

    # 计算三个比例：外接框面积占整图面积的比例、前景轮廓面积占整图面积的比例、轮廓在外接框内的填充度（即轮廓实际覆盖了多少框内面积）。
    full_area = float(w * h)
    box_ratio = (bw * bh) / full_area
    fg_ratio = cv2.contourArea(largest) / full_area
    fill = float(cv2.contourArea(largest)) / float(max(1, bw * bh))

    # 置信度从 1.0 开始，按框过大/过小、填充度低、前景占比低这几种情况逐项打折降低。
    conf = 1.0
    if box_ratio > 0.90:
        conf *= 0.15
    elif box_ratio > 0.75:
        conf *= 0.55
    if box_ratio < 0.05:
        conf *= 0.25
    if fill < 0.30:
        conf *= 0.5
    if fg_ratio < 0.02:
        conf *= 0.4

    if box_ratio > 0.90 or box_ratio < 0.02:
        # 遇到极端比例时不返回原始轮廓框，而是退化为整图框并压低置信度，由下游代码根据低置信度判定结果不可用。
        return 0, 0, w, h, max(0.0, min(1.0, conf))
    return int(x), int(y), int(bw), int(bh), max(0.0, min(1.0, conf))


def region_boxes(subject, shape) -> dict:
    """
    由主体框按预设比例推算出各部位（如眼周、蜡膜、羽毛）的子框。

    比例参数放在 config 配置文件里，这样在阶段三换成分割掩码推导时方便对比两种口径的差异。返回的所有框都裁到图像范围内，避免越界索引导致报错。
    """
    sx, sy, sw, sh = subject
    h, w = shape[:2]
    boxes = {}
    # x1/y1 先夹紧到图像范围内，x2/y2 夹到图像内且强制不小于 x1+1 / y1+1，避免极小主体或缩放舍入产生负宽高（即框的宽或高变成零或负数）。
    for name, (rx, ry, rw, rh) in C.M1_REGIONS.items():
        x1 = int(round(sx + rx * sw))
        y1 = int(round(sy + ry * sh))
        x2 = int(round(x1 + rw * sw))
        y2 = int(round(y1 + rh * sh))
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        boxes[name] = (x1, y1, x2, y2)
    return boxes


def crop(view: dict, box) -> dict:
    """
    按给定的框裁出各通道的子图，供后续指标计算使用。
    """
    x1, y1, x2, y2 = box
    return {k: v[y1:y2, x1:x2] for k, v in view.items()}


# ---------------------------------------------------------------- 指标


def metric_eye_redness(part: dict) -> dict:
    """
    眼周红度指标，用来衡量鹦鹉眼睛周围区域偏红的程度。

    Lab 是一种把颜色拆成三个通道的色彩空间，其中 a* 通道正方向代表红色——鹦鹉眼周发炎、充血或分泌物增多时，该区域的红度会系统性地高于健康个体。这里同时取均值和 95 分位两个统计量：均值反映整体偏红程度，95 分位反映局部最红的那一小块——有些病变只集中在眼角，均值会被周围正常区域稀释，此时 95 分位更敏感。
    """
    # 统一转为 float32（32 位浮点数，即带小数点的数）后再求均值和分位数，保证与后续 z 分数计算的浮点精度口径一致。z 分数是把原始值换算成"偏离均值多少个标准差"的标准化量，如果前后浮点精度不同会引入误差。
    a = part["a"].astype(np.float32)
    return {
        "eye_redness_mean": float(a.mean()),
        "eye_redness_p95": metrics.percentile(a, C.M1_REF_PERCENTILE),
    }


def metric_cere(part: dict) -> dict:
    """
    蜡膜（鹦鹉喙根部的肉质区域）指标。

    健康鹦鹉的蜡膜表面湿润光滑，会形成成片的高光；异常时可能出现结痂、干燥脱屑或异常角化，表现为高光碎裂、颜色不均。因此用两个量刻画：高光像素占比下降、以及饱和度分布变宽（颜色斑驳）。
    """
    v = part["V"].astype(np.float32)
    s = part["S"].astype(np.float32)

    # 待确认：v 为空时，下一行的 np.percentile 会先抛异常，后面的 v.size 保护来不及生效；当前调用方 region_boxes 保证区域至少 1 像素。
    # 高光判据取 V 通道（明度）的上尾部分。用绝对阈值 200 在多数照片上偏严格，改为相对该区域自身分布取 85 分位以上作为高光门槛，适应性更好。
    hi_thr = max(180.0, float(np.percentile(v, 85)))
    highlight_ratio = float(np.mean(v >= hi_thr)) if v.size else 0.0

    return {
        "cere_highlight_ratio": highlight_ratio,
        "cere_sat_std": float(s.std()) if s.size else 0.0,
    }


def metric_plumage(part: dict) -> dict:
    """
    羽毛粗糙度指标，衡量鹦鹉羽毛区域的纹理细节丰富程度。

    使用拉普拉斯响应的分位数来衡量，而不是方差。拉普拉斯响应是一种检测图像边缘和细节的运算，响应越大说明该处纹理越粗糙。

    为什么不用方差：实测 97 张真实照片的拉普拉斯方差从 11.9 到 7236.6，相差三个数量级，呈明显重尾分布（即少数极端值远大于大多数）。方差的估计对极端值极其敏感，导致同一批照片换一个划分就会让均值差出 300 以上——这不是数据本身变化，是统计量本身不稳定。

    改用 75 分位与 95 分位两个稳健统计量后（分位数不受极端值拉偏），极端样本仍会被记录（体现在 95 分位上），但不会把整体分布带偏。这样该指标在标定集与评估集之间才有可比性，阈值也才有意义。

    注意：这个指标与"对焦是否清晰"共用同一个物理量，因此使用时必须结合 M0 的质量检查。一张失焦照片会给出极低的分位数，看起来像"羽毛非常顺滑"，实际是图像本身没细节。
    """
    gray = part["gray"]
    if gray.size == 0:
        return {"plumage_lap_var": 0.0, "plumage_lap_p75": 0.0,
                "plumage_lap_p95": 0.0}

    # Laplacian 响应有正负号，取绝对值后分位数衡量的才是边缘强度大小，不受方向影响。
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    return {
        # 保留方差字段以兼容旧结果文件与报告中的历史表格，但判定只用下面两个稳健分位数。
        "plumage_lap_var": float(lap.var()),
        "plumage_lap_p75": float(np.percentile(lap, 75)),
        "plumage_lap_p95": float(np.percentile(lap, 95)),
    }


def compute_metrics(view: dict, subject) -> dict:
    """
    一次算出全部指标。
    """
    boxes = region_boxes(subject, view["bgr"].shape)
    out = {}

    # 双眼合并计算：左右眼的红度在健康个体上应高度相关，分开会引入因姿态导致的一侧不可见问题（比如某只眼被遮住）。合并后按两区像素一起统计。
    eye_parts = [crop(view, boxes["eye_left"]), crop(view, boxes["eye_right"])]
    # 两区 a* 像素拼接后一起统计，像素更多的区域自然在分布中占更大权重，而不是先算两区均值再平均——后者会让两个面积差异很大的区域被等权对待。
    eye_a = np.concatenate([p["a"].ravel() for p in eye_parts]) if eye_parts else np.array([])
    if eye_a.size:
        out["eye_redness_mean"] = float(eye_a.astype(np.float32).mean())
        out["eye_redness_p95"] = metrics.percentile(eye_a, C.M1_REF_PERCENTILE)
    else:
        out["eye_redness_mean"] = 0.0
        out["eye_redness_p95"] = 0.0

    out.update(metric_cere(crop(view, boxes["cere"])))
    out.update(metric_plumage(crop(view, boxes["plumage"])))

    return out, boxes


# ---------------------------------------------------------------- 参考分布


def fit_reference(metric_rows) -> dict:
    """
    用健康样本拟合各指标的参考分布，并剔除退化指标。

    保存均值、标准差与高分位，用于把新样本的指标换算成 z 分数和"超出 95% 分位"这类可复核表述。标准差下限设为一个小正数，防止某指标在参考集上几乎不变时除零。

    ## 为什么要检测退化指标

    任何指标若在健康标定集上近似常数（所有样本值都差不多），其 z 分数就几乎没有判别力，却仍会占用指标名额并出现在报告里。退化检测把这类指标显式标出不参与判定，而不是让它悄悄留在 max-z 里充数。

    ## 判据与处置

    用**四分位距 IQR / |中位数|** 作为唯一判据，低于阈值即判退化并从判定中剔除。IQR（四分位距）是第 75 百分位减去第 25 百分位的值，代表中间 50% 数据的离散范围。选择 IQR 而不是极差（最大值减最小值），是因为 IQR 只看中间 50% 的离散度，不受个别离群值影响；用相对量（除以中位数）是因为各指标量纲差异很大（接近 0 的比例值与百余量级的 Lab 值并存），绝对阈值无法共用。

    被标为退化的指标仍保留在 reference 里并标记 `degenerate=True`，以便报告如实说明"这个指标存在但无效"，而不是悄悄消失。
    """
    ref = {}
    keys = list(C.M1_METRIC_DIRECTION.keys())
    for k in keys:
        # 只统计该指标存在且为有限值的样本，NaN（非数字）和 Inf（无穷大）不进入参考分布，避免污染均值和分位数。
        vals = [row[k] for row in metric_rows if k in row and np.isfinite(row[k])]
        if not vals:
            # 无有效样本时给出退化占位；std=1.0 只是避免后续除零，不代表真实离散度。
            ref[k] = {"mean": 0.0, "std": 1.0,
                      "p95": 0.0, "p05": 0.0, "n": 0,
                      "degenerate": True, "degenerate_reason": "标定集无有效取值"}
            continue
        arr = np.asarray(vals, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std())
        # 相对离散度用 IQR / |中位数|：IQR 只看中间 50% 的数据范围，不受离群值影响，比极差更稳健。
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        # 中位数接近 0 时改用 1.0 作分母，避免相对量除零或爆炸（分母趋近零会让比值变得极大）。
        scale = abs(float(q50)) if abs(float(q50)) > 1e-12 else 1.0
        rel_iqr = iqr / scale

        degenerate = rel_iqr < C.M1_DEGENERATE_REL_IQR
        reason = ""
        if degenerate:
            reason = ("四分位距/中位数 = %.6f，低于下限 %.4f；该指标在健康集上"
                      "近似常数（取值 %.6f~%.6f，标准差 %.6f），无判别力"
                      % (rel_iqr, C.M1_DEGENERATE_REL_IQR,
                         float(arr.min()), float(arr.max()), std))

        # std 下限设为 1e-3 防止后续 z 分数计算时除以零；p05 用 100 减去上界分位数的方式对称取得。
        ref[k] = {
            "mean": mean,
            "std": float(max(std, 1e-3)),
            "p95": float(np.percentile(arr, C.M1_REF_PERCENTILE)),
            "p05": float(np.percentile(arr, 100 - C.M1_REF_PERCENTILE)),
            "n": int(arr.size),
            "iqr": iqr,
            "rel_iqr": rel_iqr,
            "degenerate": bool(degenerate),
        }
        if degenerate:
            ref[k]["degenerate_reason"] = reason
    return ref


def score_against_reference(metrics_row, ref) -> dict:
    """
    将各项指标换算成 z 分数（衡量某个值偏离正常水平有多远的统计量），并判断是否越界。

    z 只按可疑方向计算：对「数值越大越可疑」的指标取正向 z，对「数值越小越可疑」的指标取负向 z。这样所有指标的 z 统一变成「越大越可疑」，下游做融合时就不用再关心每个指标的方向了。

    ## 退化指标不参与判定

    标定时被标记 `degenerate=True` 的指标（在健康样本集上近似为常数，没有区分能力）在这里会被跳过：既不算 z，也不写入 flags。原因很直接：这种指标的 z 始终约为 0，留在 max-z 里只会稀释判定效果；而且「保留一个永远不会触发的指标」会让指标数量看起来比实际多，属于自欺欺人。

    但它仍然以 `degenerate=True` 的状态出现在返回值里，报告要如实写明这个指标存在但无效。
    """
    details = {}
    flags = []
    degenerate_keys = []
    for k, row_ref in ref.items():
        if k not in metrics_row:
            # 参考数据里有、但当前样本没有的指标直接跳过，不补默认值——补一个编造的值会干扰判定。
            continue
        v = float(metrics_row[k])
        if row_ref.get("degenerate"):
            # 退化指标保留数值与标记原样输出，但不参与 z 计算和越界判定。
            degenerate_keys.append(k)
            details[k] = {
                "value": v,
                "z": 0.0,
                "reference_mean": row_ref["mean"],
                "reference_p95": row_ref["p95"],
                "exceeded": False,
                "label": C.M1_METRIC_LABELS.get(k, k),
                "part": C.M1_METRIC_PART.get(k, "unknown"),
                "degenerate": True,
                "degenerate_reason": row_ref.get("degenerate_reason", ""),
            }
            continue

        # 方向从 config 中读取：`True` 表示数值越大越可疑，`False` 时翻转 z 的符号，使所有指标的 z 统一成「越大越可疑」。
        bigger_is_worse = C.M1_METRIC_DIRECTION.get(k, True)
        z = (v - row_ref["mean"]) / row_ref["std"] if row_ref["std"] else 0.0
        if not bigger_is_worse:
            z = -z

        # 待确认：exceeded 用 config 里的全局 `M1_Z_THRESHOLD` 判定，而 run() 最终使用的是健康集分位算出的阈值，同一份评分里存在两套越界口径。
        exceeded = z >= C.M1_Z_THRESHOLD
        details[k] = {
            "value": v,
            "z": float(z),
            "reference_mean": row_ref["mean"],
            "reference_p95": row_ref["p95"],
            "exceeded": bool(exceeded),
            "label": C.M1_METRIC_LABELS.get(k, k),
            # 部位归因：让「哪个部位可疑」能从指标名直接读出来，而不是在报告里再手工维护一份映射表。
            "part": C.M1_METRIC_PART.get(k, "unknown"),
            "degenerate": False,
        }
        if exceeded:
            flags.append(k)
    # 有效指标数要扣除退化项，避免报告把「存在但无效」的指标也计入总数。
    return {"metrics": details, "flags": flags, "n_flags": len(flags),
            "degenerate_metrics": degenerate_keys,
            "n_effective_metrics": len(details) - len(degenerate_keys)}


def parts_from_flags(flag_keys, threshold: float = None, details: dict = None) -> list:
    """
    将越界的指标名按部位归并成一个列表。

    同一个部位可能有多个指标同时越界（比如眼周同时有均值与 95 分位两个指标超标），归并后每个部位只出现一次，并附带所有命中的指标名称，方便界面和报告直接展示。
    """
    # 待确认：`threshold` 与 `details` 两个参数在函数体内未使用，保留签名可能是为了兼容旧调用。
    parts = {}
    for k in flag_keys:
        part = C.M1_METRIC_PART.get(k, "unknown")
        parts.setdefault(part, []).append(C.M1_METRIC_LABELS.get(k, k))
    # sorted 保证部位输出顺序稳定，便于界面与报告比对时不会因顺序变化而混淆。
    return [{"part": p, "metrics": ms} for p, ms in sorted(parts.items())]


# ---------------------------------------------------------------- 单图判定


def analyze(path: str, ref: dict = None) -> dict:
    """
    分析单张图片，返回指标、部位框与判定结果。

    ref 为空时不做异常判定，只输出原始指标值。这样 M1 可以先用一部分数据拟合参考分布，再对另一部分做判定，避免用同一批数据既定标准又做检验。
    """
    bgr = imio.imread(path)
    if bgr is None:
        return {"path": imio.to_relative(path, C.ROOT), "ok": False,
                "reason": "读图失败"}

    proc, mid = m0.prepare(bgr)
    if proc is None:
        return {"path": imio.to_relative(path, C.ROOT), "ok": False,
                "reason": "预处理失败"}

    quality = m0.image_quality(proc)
    # 定位模块读 bgr（彩色图像），指标模块读 a/gray 等视图；二者都来自同一份预处理结果。
    view = mid["views"]
    sx, sy, sw, sh, conf = locate_subject(view)
    subject = (sx, sy, sw, sh)
    values, boxes = compute_metrics(view, subject)

    # 定位不可靠时仍然把指标算出来（便于排查问题），但标记 `result_usable=False`，由调用方与界面决定是否给出结论。理由见 locate_subject 的说明。
    locate_ok = bool(conf >= C.M1_MIN_LOCATE_CONFIDENCE) and bool(quality["usable"])

    out = {
        "path": imio.to_relative(path, C.ROOT),
        "ok": True,
        "quality": quality,
        "subject": [int(v) for v in subject],
        "locate_confidence": float(conf),
        "locate_ok": bool(conf >= C.M1_MIN_LOCATE_CONFIDENCE),
        "result_usable": locate_ok,
        "boxes": {k: [int(c) for c in v] for k, v in boxes.items()},
        "metrics": values,
    }
    if not quality["usable"]:
        out["unusable_reason"] = "图像质量不合格：%s" % quality["reason"]
    elif not out["locate_ok"]:
        out["unusable_reason"] = (
            "无法可靠定位鹦鹉主体（置信度 %.2f 低于 %.2f），请让鸟占据画面更大面积后重拍"
            % (conf, C.M1_MIN_LOCATE_CONFIDENCE))

    # 只在传入了参考分布时才评分；拟合阶段不传 ref，只输出原始指标。
    if ref:
        out["scoring"] = score_against_reference(values, ref)
    return out


# ---------------------------------------------------------------- 批处理


def load_healthy_paths() -> tuple:
    """
    从 manifest（记录所有样本信息的清单文件）中取出全部健康样本，并区分真实拍摄与合成来源。

    返回 `([(路径, 是否真实), ...], 异常路径列表)`。

    为什么要区分来源：真实拍摄与受控合成的数据分布差异极大，实测在合成数据上标定的参考分布直接用于真实照片时，误报率高达 44%。这两类数据绝不能混在一起做标定，否则指标既不代表真实性能、也不代表合成性能，两头不靠。
    """
    manifest = common.read_json(C.MANIFEST, default={}) or {}
    healthy, abnormal = [], []
    for rec in manifest.get("records", []):
        # 只取体态通道。这条规则是修复一个严重 bug 时加的：D2 数据接入后，manifest 里有 2404 条 label=healthy 的**鸡粪便**记录，而本函数原来只看 label 不看通道，把这些粪便图当成了「健康鹦鹉照片」，导致 M1 的参考分布里混进 2404 张粪便图，误报率立刻失去意义，同时 M1 的耗时从 20 秒涨到几分钟。通道与数据层是两回事，这里必须按通道过滤，不能只看标签。
        if rec.get("channel", C.CHANNEL_POSTURE) != C.CHANNEL_POSTURE:
            continue
        p = os.path.join(C.ROOT, rec.get("path", ""))
        # manifest 里的路径按项目根目录拼接后必须确认文件确实存在，否则跳过。
        if not os.path.exists(p):
            continue
        label = rec.get("label", "healthy")
        # 只有 source == "REAL" 才算真实拍摄，缺少该字段或其它来源一律按合成处理。
        is_real = rec.get("source") == "REAL"
        if label == "healthy":
            healthy.append((p, is_real))
        elif label == "abnormal":
            abnormal.append(p)
    return healthy, abnormal


def max_z(scoring: dict) -> float:
    """
    取所有指标 z 分数中最大的那一个，作为这条样本唯一的判别分数。z 分数就是把某个指标的原始值换算成"离正常均值有几个标准差远"的统一尺度。

    为什么不直接数"有几个指标越界"：如果给 6 个指标各自设 z>=1.1 的判定线，只要任何一个越界就报警，那一个完全健康的样本就有 6 次独立触发机会。在正态分布下，单个指标单侧超出 1.1σ 的概率约 13.5%，六个指标全都不越界的概率只有 (1-0.135)^6 ≈ 40%，误报率就被抬到 60% 左右——实测正是 38%~50%。这属于典型的"多重比较"问题：同一个样本被反复检验，假阳性机会成倍增加，不是方法本身不行。

    改为先对各指标取最大 z，再做一次判定，就把比较次数归一成一次。阈值也就可以直接用健康样本分布的分位数来定，含义清晰、可复现。
    """
    # 没有评分结果或缺少指标时直接返回 0.0，后续拿这个值去跟阈值比较就不会触发报警。
    if not scoring or not scoring.get("metrics"):
        return 0.0
    return max(d.get("z", 0.0) for d in scoring["metrics"].values())


def select_threshold_from_healthy(fit_healthy_scored, target_far: float = 0.05) -> dict:
    """
    用健康标定样本的 max-z 分布来确定报警阈值。

    取 95 分位意味着把误报率设计控制在 5%——也就是说，健康鹦鹉被误判为异常的比例预期不超过 5%。之所以选择"控制误报"而不是"最大化 F1"（F1 是精确率和召回率的调和平均，需要同时有两类样本才能算），理由来自实际使用场景：主人拿手机随手一拍就报警的工具没人会用，而漏判的代价由"建议观察"这一档来兜底——只要接近阈值就提示留意，不必等到越线才算。

    注意这个函数只接收健康样本。单类范式下没有负类（即异常样本不参与建模），因此不存在 F1、敏感度这类需要两类样本才能计算的指标，阈值只能由健康分布本身确定。
    """
    # 每个样本只贡献一个 max-z 值，最终阈值就是这批 max-z 的 1 - target_far 分位数。
    zs = [max_z(r["scoring"]) for r in fit_healthy_scored]
    if not zs:
        # 没有可用样本时退回 config 里的默认阈值；n=0 让调用方一眼就能看出这个阈值尚未经过实际标定。
        return {"threshold_far": C.M1_Z_THRESHOLD, "target_far": target_far, "n": 0}

    zs_sorted = np.sort(np.asarray(zs, dtype=float))
    # target_far=0.05 对应取 95 分位；先把 q 夹到 0~100 的范围内，防止传入非法比例导致计算出错。
    q = float(np.clip(1.0 - target_far, 0.0, 1.0)) * 100.0
    thr_far = float(np.percentile(zs_sorted, q))

    return {
        "threshold_far": thr_far,
        "target_far": target_far,
        "n": len(zs),
        "healthy_max_z_mean": float(np.mean(zs_sorted)),
        "healthy_max_z_p95": float(np.percentile(zs_sorted, 95)),
    }


def count_flags(metric_details: dict, threshold: float) -> int:
    """
    按指定的阈值重新统计越界指标的个数。

    score_against_reference 在算 z 分数时用的是 config 里的默认阈值来标记 exceeded（是否越界），但选阈值时需要拿同一批 z 值换不同的门槛重新计数，所以这里直接读 z 而不读已有的 exceeded 标记。
    """
    # 待确认：文档称"算 z 时用 config 默认阈值"，但 z 计算本身并不依赖阈值；只有 score_against_reference 里的 exceeded 标记用到了 M1_Z_THRESHOLD。
    n = 0
    for _k, d in metric_details.items():
        if d.get("z", 0.0) >= threshold:
            n += 1
    return n


def _predict(scored, threshold: float) -> list:
    """
    按给定的阈值把样本判成 0（正常）或 1（异常）。
    """
    return [1 if count_flags(r["scoring"]["metrics"], threshold) > 0 else 0
            for r in scored]


def _pick_samples(scored, threshold: float, per_group: int = 6) -> list:
    """
    挑出用于摘要展示的样本。

    这里刻意不取前 N 条，原因有两条：一是测试集按"先健康、后异常"的顺序拼接，取前 N 条会清一色全是健康样本，摘要里的"部位归因示例"就会完全为空；二是异常样本内部又按部位类型成组排列，取前 N 条只会展示同一类异常。这两种问题都不会报错，只会让输出看起来正常、实际什么都没展示出来。

    改为分组抽样，并在每组内按命中部位去重，保证各类异常都能被看到。
    """
    def flagged(r):
        """
        返回某条样本在给定阈值下是否会被判定为报警。
        """
        return max_z(r["scoring"]) >= threshold

    def hit_parts(r):
        """
        返回该样本越界指标所属部位的去重排序元组，用作分组去重的键——相同部位组合的样本只展示一次，避免摘要里重复出现同类样例。
        """
        return tuple(sorted({
            C.M1_METRIC_PART.get(k, "unknown")
            for k, d in r["scoring"]["metrics"].items() if d["z"] >= threshold
        }))

    # 四组顺序：异常报警、异常未报警、健康报警、健康未报警；每组最多取 per_group 条，尽量让摘要同时展示命中与未命中的样例。
    groups = [
        [r for r in scored if r["label"] == "abnormal" and flagged(r)],
        [r for r in scored if r["label"] == "abnormal" and not flagged(r)],
        [r for r in scored if r["label"] == "healthy" and flagged(r)],
        [r for r in scored if r["label"] == "healthy" and not flagged(r)],
    ]

    picked = []
    # seen_parts 跨四个分组共享，首轮按部位组合去重时不会在后续组重复展示同一组合。
    seen_parts = set()
    for group in groups:
        # 第一轮：每种部位组合各取一条，保证多样性。
        for r in group:
            if len([x for x in picked if x in group]) >= per_group:
                break
            key = hit_parts(r)
            if key and key in seen_parts:
                continue
            seen_parts.add(key)
            picked.append(r)
        # 第二轮：如果第一轮选出的数量不够 per_group，就从剩余样本中补足，此时不再做部位去重。
        for r in group:
            if len([x for x in picked if x in group]) >= per_group:
                break
            if r not in picked:
                picked.append(r)

    # 摘要字段按调用方传入的 threshold 重新统计越界个数，不直接复用 scoring 里的 flags——因为阈值可能已经更新过，旧标记不再可靠。
    out = []
    for r in picked:
        out.append({
            "path": r["path"],
            "label": r["label"],
            "parts": parts_from_flags(
                [k for k, d in r["scoring"]["metrics"].items() if d["z"] >= threshold]),
            "max_z": max_z(r["scoring"]),
            "values": r["metrics"],
        })
    return out


def run(verbose: bool = True, save_result: bool = True) -> dict:
    """
    按单类范式跑一遍 M1：只用健康样本建模，只报告误报率。

    这个函数的方法论取向必须讲清楚，因为它与常见的"二分类"评估完全不同。

    判病范式：本项目把"是否生病"重新表述为"各部位相对正常状态偏离了多少"。也就是说，模型只学"正常长什么样"，偏离正常模型即标记异常。这样做的前提是训练数据全部是健康鹦鹉——这正是我们手上的数据现状（97 张真实健康照片）。

    为什么不用二分类：真实家养鹦鹉的患病照片涉及隐私与伦理，难以收集；而没有病鸟样本就无法训练二分类器，即使造出合成病图，测出来的也只是"能否识别人造扰动"，不是真实检出能力。单类范式绕开了这个死结。

    评估口径：既然只有健康样本，唯一能如实测量的指标就是误报率——把健康鹦鹉误判为异常的比例。项目不报告召回率，也不报告 AUC（AUC 是一种综合衡量分类器区分能力的指标，但需要正负两类样本才能计算）。这是主动选择的诚实，而不是遗漏。报告与 PPT 中会明确写这一点。

    数据划分：97 张真实照片按固定种子拆成两半，一半用于标定参考分布与阈值，另一半完全不参与任何参数确定，只用于评估。若不拆，阈值与评估共用同一批数据，误报率会被系统性低估，那样测出来的数字没有意义。
    """
    if verbose:
        con.section("传统视觉指标")

    healthy, abnormal = load_healthy_paths()
    if not healthy:
        if verbose:
            con.warn("manifest 中没有可用健康样本，先运行 data/build_dataset.py")
        return {"module": "m1", "ok": False, "reason": "无可用健康样本"}

    # 真实照片和合成图像分开统计，避免把两种来源混在一起报数导致口径不清。
    real_paths = [p for p, is_real in healthy if is_real]
    syn_paths = [p for p, is_real in healthy if not is_real]
    # 待确认：真实照片达到 20 张才作为标定域，这一门槛的依据未在本模块说明。
    is_real_domain = len(real_paths) >= 20

    # 优先用真实照片。只有当真实数据不足时才退回合成数据，并在结果里标明来源，方便调用方区分。
    pool = real_paths if is_real_domain else (real_paths or syn_paths)
    domain = "REAL" if is_real_domain else "SYNTHETIC"

    # 这里有一个需要确认的不一致：如果真实照片不够 20 张但并非空集，pool 里装的仍然是 real_paths（真实图片的路径列表），但 domain 变量却被标成了 "SYNTHETIC"，这和上面说的「在结果里标明数据来源」对不上。接下来用固定随机种子打乱样本顺序，再按 DEMO_TRAIN_RATIO 的比例把数据切成标定集和评估集，两部分不重叠，保证后续拟合和评估用的是不同的样本。
    rng = np.random.RandomState(C.SEED)
    idx = np.arange(len(pool))
    rng.shuffle(idx)
    # n_fit 表示标定集的样本数量：先按比例计算并取整，且至少保留 2 个；如果总样本超过 1 张，再把 n_fit 压缩到最多 len(pool)-1，这样评估集里至少还剩 1 张，不会出现评估集为空的情况。
    n_fit = max(2, int(round(len(pool) * C.DEMO_TRAIN_RATIO)))
    n_fit = min(n_fit, len(pool) - 1) if len(pool) > 1 else len(pool)
    fit_paths = [pool[i] for i in idx[:n_fit]]
    test_paths = [pool[i] for i in idx[n_fit:]]

    # 第一步：只用标定集来拟合参考分布。注意这里必须过滤掉 result_usable 为 False 的样本——定位失败的样本，它检测出来的部位框位置是错的，从这个错误的框里算出的指标不能反映该部位的真实状态。如果把这些坏样本放进拟合集，会污染参考分布的均值和标准差，进而导致后面算出的阈值整体失准。
    fit_rows = []
    n_fit_rejected = 0
    for p in fit_paths:
        r = analyze(p)
        if not r.get("ok"):
            continue
        if not r.get("result_usable", True):
            n_fit_rejected += 1
            continue
        fit_rows.append(r["metrics"])

    if not fit_rows:
        if verbose:
            con.fail("参考分布拟合失败：标定集中没有可用的样本")
        return {"module": "m1", "ok": False, "reason": "标定集无可用样本",
                "n_rejected": n_fit_rejected}

    ref = fit_reference(fit_rows)

    # 第二步：用标定集自身的 max-z 分数分布来定阈值，设计目标是把误报率控制在 5%。这里的 z 是指某个指标偏离正常范围多少个标准差，max-z 就是所有指标里偏离最大的那个值；用它来设定报警门槛。
    fit_scored = []
    for p in fit_paths:
        r = analyze(p, ref)
        if r.get("ok") and r.get("result_usable", True):
            fit_scored.append(r)
    threshold_info = select_threshold_from_healthy(fit_scored)
    thr = threshold_info["threshold_far"]

    # 第三步：在完全独立的评估集上测量实际的误报率。评估集没有参与过标定集的拟合，所以测出来的结果是可信的。
    eval_scored = []
    n_eval_rejected = 0
    for p in test_paths:
        r = analyze(p, ref)
        if not r.get("ok"):
            continue
        if not r.get("result_usable", True):
            n_eval_rejected += 1
            continue
        eval_scored.append(r)

    if not eval_scored:
        if verbose:
            con.fail("评估集为空，无法计算误报率")
        return {"module": "m1", "ok": False, "reason": "评估集为空",
                "n_rejected": n_eval_rejected}

    maxz_eval = [max_z(r["scoring"]) for r in eval_scored]
    n_alarm = sum(1 for z in maxz_eval if z >= thr)
    far = n_alarm / float(len(eval_scored))

    # 误报率必须附带置信区间（一种表示估计不确定范围的统计量）。比如 27 张样本里 0 次报警，并不代表误报率就是 0%，只能说「有很大把握认为它低于某个上界」。如果只报一个点值而不给范围，会误导读者，答辩时也会被一句「样本才 27 张」直接问住。
    far_ci = metrics.proportion_ci(n_alarm, len(eval_scored))

    # 统计各指标在评估集上的越界次数（即被判定为异常的次数），用来看哪个部位最容易产生误报。需要注意的是，退化指标（即在健康标定集上近似不变、几乎没有区分能力的指标）的 z 值恒约为 0，越界次数必然也是 0；这里把它单独标出来，以免读者把「0 次误报」误解成「该指标表现很好」——实际上它根本没有在起作用。
    per_metric_far = {}
    for k in C.M1_METRIC_DIRECTION:
        # 用 get(..., {}).get("z", -1e9) 的方式处理缺失指标：如果某个样本缺少某项指标，就给它一个极低的分数（-1e9），这样它绝不会被计为报警，避免因数据缺失而产生假阳性。
        n = sum(1 for r in eval_scored
                if r["scoring"]["metrics"].get(k, {}).get("z", -1e9) >= thr)
        per_metric_far[k] = {
            "n_alarm": n,
            "far": n / float(len(eval_scored)),
            "label": C.M1_METRIC_LABELS.get(k, k),
            "part": C.M1_METRIC_PART.get(k, "unknown"),
            "degenerate": bool(ref.get(k, {}).get("degenerate")),
        }

    per_metric_stats = {}
    for k in C.M1_METRIC_DIRECTION:
        vals = [r["metrics"].get(k, float("nan")) for r in eval_scored]
        # 用 v == v 来过滤 NaN（Not a Number，表示无效数值）——在浮点数运算中，NaN 不等于自身，所以这个写法能把所有无效值筛掉。如果过滤后列表为空，说明该指标在评估集上全部缺失，直接跳过不统计。
        vals = [v for v in vals if v == v]
        if vals:
            arr = np.asarray(vals, dtype=float)
            per_metric_stats[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "p95": float(np.percentile(arr, 95)),
                "reference_mean": ref[k]["mean"],
                "reference_p95": ref[k]["p95"],
            }

    result = {
        "module": "m1",
        "ok": True,
        "paradigm": "one-class（只用健康样本建模）",
        "domain": domain,
        "n_real_available": len(real_paths),
        "n_synthetic_available": len(syn_paths),
        "n_fit": len(fit_rows),
        "n_eval": len(eval_scored),
        "n_fit_rejected": n_fit_rejected,
        "n_eval_rejected": n_eval_rejected,
        "min_locate_confidence": C.M1_MIN_LOCATE_CONFIDENCE,
        "threshold": threshold_info,
        "threshold_used": thr,
        "false_alarm_rate": far,
        "false_alarm_ci": far_ci,
        "n_alarm": n_alarm,
        "maxz_stats": {
            "mean": float(np.mean(maxz_eval)),
            "median": float(np.median(maxz_eval)),
            "p95": float(np.percentile(maxz_eval, 95)),
            "max": float(np.max(maxz_eval)),
        },
        "reference": ref,
        # 退化指标必须显式上报：报告和界面需要能读到「哪个指标虽然存在但实际上是无效的、以及为什么无效」，否则读者会以为所有指标都在正常参与判定，忽略了实际失效的部分。
        "degenerate_metrics": sorted(k for k, v in ref.items() if v.get("degenerate")),
        "n_effective_metrics": len([k for k, v in ref.items() if not v.get("degenerate")]),
        "degenerate_rule": ("四分位距/中位数 < %.4f 判为退化指标，"
                            "该指标不参与 max-z 判定" % C.M1_DEGENERATE_REL_IQR),
        "per_metric_far": per_metric_far,
        "per_metric_stats": per_metric_stats,
        "samples": [
            {
                "path": r["path"],
                # 在当前单类范式下（只用健康样本做评估），评估集全部来自健康池，所以标签恒为 "healthy"。这里不再从 analyze 函数的返回值里取标签，是因为那个函数只负责计算指标数值，并不关心样本属于哪个集合；让它同时携带标签信息反而会混淆各自的职责。
                "label": "healthy",
                "parts": parts_from_flags(
                    [k for k, d in r["scoring"]["metrics"].items() if d["z"] >= thr]),
                "max_z": max_z(r["scoring"]),
                "values": r["metrics"],
            }
            for r in eval_scored
        ],
        # 如果存在合成异常样本（人工生成的异常数据），把它们作为「受控参考」单独列出来展示，不并入主指标的统计中，以免影响评估结果的纯净性。
        "synthetic_abnormal_note": (
            "合成异常样本 %d 张仅作管线连通性验证，不参与误报率统计，"
            "也不构成真实检出能力的证据" % len(abnormal)) if abnormal else "",
    }

    if save_result:
        # 当 save_result 为真时，执行两项磁盘写入操作：把结果写成 m1_result.json 文件，并保存若干张在图上叠加了部位框的可视化图片。这两项都会产生磁盘副作用（即在硬盘上创建或修改文件）。
        common.write_json(os.path.join(C.OUTPUT_DIR, "m1_result.json"), result)
        save_overlay(eval_scored, thr, ref)

    if verbose:
        con.ok("判别范式：单类（只用健康样本建模，不设病类）")
        con.ok("数据域：%s（真实照片 %d 张，合成 %d 张）"
               % ("真实拍摄" if domain == "REAL" else "受控合成",
                  len(real_paths), len(syn_paths)))
        con.info("标定集 %d 张，评估集 %d 张（两者严格不重叠）"
                 % (len(fit_rows), len(eval_scored)))
        if n_fit_rejected or n_eval_rejected:
            con.warn("因定位或质量不合格被排除：标定集 %d 张，评估集 %d 张"
                     % (n_fit_rejected, n_eval_rejected))
            con.muted("这些照片不参与指标计算。宁可少算几张，也不把错位部位的结果"
                      "混进参考分布，否则阈值会被污染。", indent=6)
        con.info("阈值取自标定集 max-z 的 %.0f%% 分位：z >= %.2f"
                 % ((1 - threshold_info["target_far"]) * 100, thr))
        con.table(
            ["评估指标", "数值", "说明"],
            [
                ["误报率（点值）", common.pct(far),
                 "%d / %d 张健康照片被报警" % (n_alarm, len(eval_scored))],
                ["误报率 95% 置信区间",
                 "%s ~ %s" % (common.pct(far_ci["lo"]), common.pct(far_ci["hi"])),
                 "Wilson 区间，样本少时上界明显高于点值"],
                ["max-z 中位", common.fmt(np.median(maxz_eval), 2),
                 "偏离正常模型的典型程度"],
                ["max-z 最大", common.fmt(np.max(maxz_eval), 2),
                 "偏离最远的那一张"],
            ],
        )
        if n_alarm == 0:
            con.muted("注意：0 次报警不等于误报率为 0，只说明真实误报率很可能低于 %s。"
                      % common.pct(far_ci["hi"]), indent=6)
        con.muted("本项目不报告召回率与 AUC：手上没有真实病鸟照片，"
                  "任何召回数字都只能来自人造扰动，不能当作真实检出能力。")
        if abnormal:
            con.muted(result["synthetic_abnormal_note"])

        con.section("各指标误报贡献")
        rows = []
        for k, v in sorted(per_metric_far.items(), key=lambda kv: -kv[1]["far"]):
            rows.append([v["label"], v["part"], common.pct(v["far"]),
                         "%d" % v["n_alarm"]])
        con.table(["指标", "负责部位", "误报率", "误报数"], rows,
                  aligns=["left", "left", "right", "right"])

        con.section("真实域与标定域的数值对照")
        rows = []
        for k, v in per_metric_stats.items():
            shift = v["mean"] - v["reference_mean"]
            rows.append([C.M1_METRIC_LABELS.get(k, k),
                         common.fmt(v["reference_mean"], 3),
                         common.fmt(v["mean"], 3),
                         "%+.3f" % shift])
        con.table(["指标", "标定集均值", "评估集均值", "偏移"], rows,
                  aligns=["left", "right", "right", "right"])
        con.muted("偏移接近 0 说明两批照片来自同一分布，参考分布可用；"
                  "偏移大说明数据内部本身不一致，需要检查采集条件。")

    return result


def save_overlay(scored, threshold: float, ref=None, limit: int = 8) -> None:
    """
    保存几张带部位框的可视化图。在当前单类范式下没有「判对」「判错」之分，因为所有样本都是健康的。因此选取图片时按「报警」与「未报警」两类各取若干张：报警的那几张能看出是哪个部位的框导致了误报，未报警的那几张能看出正常情况下部位框落在哪里。这两类放在一起对比，最便于判断部位框本身定位得准不准。
    """
    # 可视化只是辅助产物：如果没有任何样本，就直接返回，不生成空文件。
    if not scored:
        return

    def flagged(r):
        """
        返回某个样本在给定阈值下是否被判定为报警。
        """
        return max_z(r["scoring"]) >= threshold

    picked = [r for r in scored if flagged(r)][:limit // 2]
    picked += [r for r in scored if not flagged(r)][:limit - len(picked)]
    if not picked:
        picked = scored[:limit]

    for r in picked:
        # analyze 函数的计算结果里不包含图像本身，所以需要按相对路径重新读取图片文件，并再跑一次预处理流程来获取处理后的图像。
        bgr = imio.imread(os.path.join(C.ROOT, r["path"]))
        if bgr is None:
            continue
        proc, mid = m0.prepare(bgr)
        # 在 proc 的副本上画框，而不是直接在原对象上修改，避免改动 prepare 函数返回的图像对象——否则后续如果还要用到这张图，就会被意外污染。
        vis = proc.copy()
        for name, box in r["boxes"].items():
            x1, y1, x2, y2 = box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(vis, name, (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        # 文件名使用 alarm/ok 标签加上路径哈希值来命名，这样既避免了中文路径可能带来的编码问题，也防止不同样本重名导致文件互相覆盖。
        tag = "alarm" if flagged(r) else "ok"
        name = "%s_%s.png" % (tag, common.stable_hash(r["path"], 8))
        imio.imwrite(os.path.join(C.VIS_DIR, "m1", name), vis)


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M1 传统视觉指标 · 单独运行")
    run()
