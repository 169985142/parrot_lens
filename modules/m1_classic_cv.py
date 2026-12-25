# -*- coding: utf-8 -*-
"""M1 传统视觉指标。

这个模块在整套系统里承担两个不可替代的作用。

第一，它是可解释性的来源。深度学习给出的是概率，概率本身不是证据；
而 M1 给出的是「眼周 a* 通道的 95 分位是 148.2，健康参考的同一分位是 131.5」，
这种表述可以直接写进报告、也能在答辩时指着图讲清楚。

第二，它是 M4 的对照基线。若深度模型打不过这几个手工指标，那说明数据量或
训练策略有问题，而不是「深度学习就是好」。这条对照关系是项目刻意保留的。

指标的设计遵循一个共同原则：每个指标都要能用一句人话解释它在测什么，
且健康样本上的分布应当相对稳定。凡是说不清物理含义的数值，一律不放进指标集。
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
    """定位鹦鹉主体，返回 (x, y, w, h, confidence)。

    优先使用 M2 的预训练检测器，失败时才退回纯图像启发式。

    为什么要这样分层：实测在 97 张真实照片上，检测器可用率 92.8%，
    而纯图像启发式只有 58%。差距的根源不是参数，而是判据本身——
    「与背景颜色不同」无法区分鸟、笼子、栖木和人手，而训练过的检测器
    学到的是鸟的形状。因此默认走检测器，启发式只作为兜底，
    这样即使检测器因环境问题不可用，系统仍然能给出结果，只是置信度更低。

    返回值保持 (x, y, w, h, confidence) 不变，因此下游无需区分来源。
    """
    # 首选：M2 检测器
    try:
        from modules import m2_detector
        bgr = view["bgr"]
        det = m2_detector.detect(bgr)
        if det.get("ok"):
            # 本项目 analyze 的 view 已按 PREP_MAX_SIDE 缩放，detect 内部同尺度缩放
            # 不会改变尺寸，因此检测框坐标可直接用于 view。
            x, y, w, h = det["box"]
            conf = float(det["confidence"])
            # 检测器置信度直接作为可用性判据，但要做范围校验：
            # 框过小说明检到了远处的鸟，框过大说明框住了背景
            ph, pw = bgr.shape[:2]
            ratio = (w * h) / float(max(1, pw * ph))
            if ratio < 0.02:
                conf *= 0.3
            elif ratio > 0.95:
                conf *= 0.2
            return int(x), int(y), int(w), int(h), max(0.0, min(1.0, conf))
    except Exception:
        # 检测器不可用（缺权重、缺 torch 等）时静默退回启发式，
        # 不在这里报错，因为本函数的调用方还在批量处理，抛异常会中断整轮
        pass

    return _locate_subject_heuristic(view)


def _locate_subject_heuristic(view: dict) -> tuple:
    """纯图像启发式的兜底定位。

    做法是把与图像边缘颜色差异明显的区域当作前景，阈值化后取最大连通域。
    实测可用率仅 58%，只在检测器不可用时使用。

    保留它的价值有两点：一是保证系统在缺权重环境下仍能运行，
    二是作为对照——报告里可以用这两个数字说明「换方法带来了多少提升」。
    """
    bgr = view["bgr"]
    h, w = bgr.shape[:2]
    lab = view["lab"].astype(np.float32)

    # 用四边 2 像素宽的边框像素作为背景样本，取中位数而非均值，
    # 少量杂物或高亮不至于把背景色带偏。
    border = np.concatenate([
        lab[0:2, :, :].reshape(-1, 3),
        lab[-2:, :, :].reshape(-1, 3),
        lab[:, 0:2, :].reshape(-1, 3),
        lab[:, -2:, :].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(border, axis=0)

    # 每个像素与背景色的 Lab 欧氏距离，距离越大越像前景。
    dist = np.linalg.norm(lab - bg_color.reshape(1, 1, 3), axis=2)
    # 归一化到 0~255：Otsu 阈值法要求单通道 8 位输入。
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 用 Otsu 自适应确定距离阈值，再闭运算补洞、开运算去孤立噪点。
    _, mask = cv2.threshold(dist_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 只保留外轮廓，并按面积取最大连通域作为主体候选。
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, w, h, 0.0

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)

    # 三个比例：外接框占整图、前景轮廓占整图、轮廓在框内的填充度。
    full_area = float(w * h)
    box_ratio = (bw * bh) / full_area
    fg_ratio = cv2.contourArea(largest) / full_area
    fill = float(cv2.contourArea(largest)) / float(max(1, bw * bh))

    # 置信度按框过大/过小、填充度低、前景占比低逐项打折。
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
        # 极端比例不返回原始轮廓框，而是退化为整图框并压低置信度，由下游判为不可用。
        return 0, 0, w, h, max(0.0, min(1.0, conf))
    return int(x), int(y), int(bw), int(bh), max(0.0, min(1.0, conf))


def region_boxes(subject, shape) -> dict:
    """由主体框按比例推导各部位框。

    比例参数放在 config 里，方便阶段三换成分割掩码推导时对比两种口径的差异。
    返回的框都裁到图像范围内，避免越界索引。
    """
    sx, sy, sw, sh = subject
    h, w = shape[:2]
    boxes = {}
    # x1/y1 先夹紧到图像内，x2/y2 夹到图像内且强制不小于 x1+1 / y1+1，
    # 避免极小主体或缩放舍入产生负宽高。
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
    """按框裁出各通道的子图，供指标计算使用。"""
    x1, y1, x2, y2 = box
    return {k: v[y1:y2, x1:x2] for k, v in view.items()}


# ---------------------------------------------------------------- 指标


def metric_eye_redness(part: dict) -> dict:
    """眼周红度。

    在 Lab 空间里，a* 通道正方向就是红。鹦鹉眼周发炎、充血或分泌物增多时，
    该区域的红度会系统性地高于健康个体。同时取均值与 95 分位两个统计量：
    均值反映整体偏红程度，95 分位反映局部最红的那一小块——有些病变只集中在
    眼角，均值会被周围正常区域稀释，此时 95 分位更敏感。
    """
    # 统一转为 float32 后再求均值和分位数，保证与后续 z 分数计算的浮点口径一致。
    a = part["a"].astype(np.float32)
    return {
        "eye_redness_mean": float(a.mean()),
        "eye_redness_p95": metrics.percentile(a, C.M1_REF_PERCENTILE),
    }


def metric_cere(part: dict) -> dict:
    """蜡膜（喙根肉质部分）指标。

    健康鹦鹉的蜡膜表面湿润光滑，会形成成片的高光；异常时可能出现结痂、
    干燥脱屑或异常角化，表现为高光碎裂、颜色不均。因此用两个量刻画：
    高光像素占比下降、以及饱和度分布变宽（颜色斑驳）。
    """
    v = part["V"].astype(np.float32)
    s = part["S"].astype(np.float32)

    # 待确认：v 为空时，下一行的 np.percentile 会先抛异常，后面的 v.size 保护来不及生效；
    # 当前调用方 region_boxes 保证区域至少 1 像素。
    # 高光判据取 V 通道的上尾。用绝对阈值 200 在多数照片上偏严格，
    # 改为相对该区域自身分布取 85 分位以上，适应性更好。
    hi_thr = max(180.0, float(np.percentile(v, 85)))
    highlight_ratio = float(np.mean(v >= hi_thr)) if v.size else 0.0

    return {
        "cere_highlight_ratio": highlight_ratio,
        "cere_sat_std": float(s.std()) if s.size else 0.0,
    }


def metric_plumage(part: dict) -> dict:
    """羽毛粗糙度。

    用拉普拉斯响应的分位数衡量，而不是方差。

    为什么不用方差：实测 97 张真实照片的拉普拉斯方差从 11.9 到 7236.6，
    相差三个数量级，呈明显重尾分布。方差的估计对极端值极其敏感，导致
    同一批照片换一个划分就会让均值差出 300 以上——这不是数据变化，
    是统计量本身不稳。

    改用 75 分位与 95 分位两个稳健统计量后，极端样本仍会被记录（体现在
    95 分位上），但不会把整体分布带偏。这样该指标在标定集与评估集之间
    才有可比性，阈值也才有意义。

    注意：这个指标与「对焦是否清晰」共用同一个物理量，因此使用时必须
    结合 M0 的质量检查。一张失焦照片会给出极低的分位数，看起来像
    「羽毛非常顺滑」，实际是图像本身没细节。
    """
    gray = part["gray"]
    if gray.size == 0:
        return {"plumage_lap_var": 0.0, "plumage_lap_p75": 0.0,
                "plumage_lap_p95": 0.0}

    # Laplacian 响应有正负号，取绝对值后分位数衡量的才是边缘强度大小。
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    return {
        # 保留方差字段以兼容旧结果文件与报告中的历史表格，
        # 但判定只用下面两个稳健分位数
        "plumage_lap_var": float(lap.var()),
        "plumage_lap_p75": float(np.percentile(lap, 75)),
        "plumage_lap_p95": float(np.percentile(lap, 95)),
    }


def compute_metrics(view: dict, subject) -> dict:
    """一次算出全部指标。"""
    boxes = region_boxes(subject, view["bgr"].shape)
    out = {}

    # 双眼合并计算：左右眼的红度在健康个体上应高度相关，分开会引入
    # 因姿态导致的一侧不可见问题。合并后按两区像素一起统计。
    eye_parts = [crop(view, boxes["eye_left"]), crop(view, boxes["eye_right"])]
    # 两区 a* 像素拼接后一起统计，像素更多的区域自然在分布中占更大权重，
    # 而不是先算两区均值再平均。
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
    """用健康样本拟合各指标的参考分布，并剔除退化指标。

    保存均值、标准差与高分位，用于把新样本的指标换算成 z 分数和
    「超出 95% 分位」这类可复核表述。标准差下限设为一个小正数，防止
    某指标在参考集上几乎不变时除零。

    ## 为什么要检测退化指标

    任何指标若在健康标定集上近似常数，其 z 分数就几乎没有判别力，
    却仍会占用指标名额并出现在报告里。退化检测把这类指标显式标出不参与判定，
    而不是让它悄悄留在 max-z 里充数。

    ## 判据与处置

    用**四分位距 IQR / |中位数|** 作为唯一判据，低于阈值即判退化并从判定中剔除。
    选择 IQR 而不是极差，是因为 IQR 只看中间 50% 的离散度，不受个别离群值影响；
    用相对量是因为各指标量纲差异很大（接近 0 的比例值与百余量级的 Lab 值并存），
    绝对阈值无法共用。

    被标为退化的指标仍保留在 reference 里并标记 `degenerate=True`，
    以便报告如实说明「这个指标存在但无效」，而不是悄悄消失。
    """
    ref = {}
    keys = list(C.M1_METRIC_DIRECTION.keys())
    for k in keys:
        # 只统计该指标存在且为有限值的样本，NaN/Inf 不进入参考分布。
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
        # 相对离散度用 IQR / |中位数|：IQR 只看中间 50%，不受离群值影响。
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        iqr = float(q75 - q25)
        # 中位数接近 0 时改用 1.0 作分母，避免相对量除零或爆炸。
        scale = abs(float(q50)) if abs(float(q50)) > 1e-12 else 1.0
        rel_iqr = iqr / scale

        degenerate = rel_iqr < C.M1_DEGENERATE_REL_IQR
        reason = ""
        if degenerate:
            reason = ("四分位距/中位数 = %.6f，低于下限 %.4f；该指标在健康集上"
                      "近似常数（取值 %.6f~%.6f，标准差 %.6f），无判别力"
                      % (rel_iqr, C.M1_DEGENERATE_REL_IQR,
                         float(arr.min()), float(arr.max()), std))

        # std 下限 1e-3 防止 z 计算除零；p05 用 100 - 上界分位对称取得。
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
    """把指标换算成 z 分数与是否越界。

    z 只按可疑方向计算：对「越大越可疑」的指标取正向 z，对「越小越可疑」
    的指标取负向 z。这样最终统一成「z 越大越可疑」，下游融合时不用再关心方向。

    ## 退化指标不参与判定

    标定时被标记 `degenerate=True` 的指标（在健康集上近似常数）在这里被跳过：
    既不进 z 计算，也不进 flags。理由很直接：它的 z 恒约为 0，
    留在 max-z 里只会稀释判定，而「保留一个永远不触发的指标」
    会让指标数量看起来比实际多，属于自证不实。

    但它仍以 `degenerate=True` 出现在返回值里，报告要如实写明这个指标存在且无效。
    """
    details = {}
    flags = []
    degenerate_keys = []
    for k, row_ref in ref.items():
        if k not in metrics_row:
            # 参考里存在但当前样本没有的指标直接跳过，不补默认值。
            continue
        v = float(metrics_row[k])
        if row_ref.get("degenerate"):
            # 保留数值与标记，但不参与 z 与越界判定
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

        # 方向取自 config：True 表示数值越大越可疑，False 时翻转 z 的符号，
        # 使所有指标的 z 都统一为「越大越可疑」。
        bigger_is_worse = C.M1_METRIC_DIRECTION.get(k, True)
        z = (v - row_ref["mean"]) / row_ref["std"] if row_ref["std"] else 0.0
        if not bigger_is_worse:
            z = -z

        # 待确认：exceeded 用 config 的全局 M1_Z_THRESHOLD 判定，而 run() 最终使用
        # 健康集分位算出的阈值，同一份评分里存在两套越界口径。
        exceeded = z >= C.M1_Z_THRESHOLD
        details[k] = {
            "value": v,
            "z": float(z),
            "reference_mean": row_ref["mean"],
            "reference_p95": row_ref["p95"],
            "exceeded": bool(exceeded),
            "label": C.M1_METRIC_LABELS.get(k, k),
            # 部位归因：让「哪个部位可疑」能从指标名直接读出来，
            # 而不是在报告里再手工维护一份映射表
            "part": C.M1_METRIC_PART.get(k, "unknown"),
            "degenerate": False,
        }
        if exceeded:
            flags.append(k)
    # 有效指标数扣除退化项，避免报告把「存在但无效」的指标算进去。
    return {"metrics": details, "flags": flags, "n_flags": len(flags),
            "degenerate_metrics": degenerate_keys,
            "n_effective_metrics": len(details) - len(degenerate_keys)}


def parts_from_flags(flag_keys, threshold: float = None, details: dict = None) -> list:
    """把越界的指标名归并成部位列表。

    同一个部位可能有多个指标越界（比如眼周同时有均值与 95 分位），
    归并后每个部位只出现一次并附带命中的指标，便于界面与报告直接展示。
    """
    # 待确认：threshold 与 details 两个参数在函数体内未使用，保留签名可能是为兼容旧调用。
    parts = {}
    for k in flag_keys:
        part = C.M1_METRIC_PART.get(k, "unknown")
        parts.setdefault(part, []).append(C.M1_METRIC_LABELS.get(k, k))
    # sorted 保证部位输出顺序稳定，便于界面与报告比对。
    return [{"part": p, "metrics": ms} for p, ms in sorted(parts.items())]


# ---------------------------------------------------------------- 单图判定


def analyze(path: str, ref: dict = None) -> dict:
    """分析单张图片，返回指标、部位框与判定。

    ref 为空时不做异常判定，只给指标。这样 M1 可以先用一部分数据拟合参考，
    再对另一部分做判定，避免用同一批数据既定标准又做检验。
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
    # 定位读 bgr，指标读 a/gray 等视图；二者都来自同一份预处理结果。
    view = mid["views"]
    sx, sy, sw, sh, conf = locate_subject(view)
    subject = (sx, sy, sw, sh)
    values, boxes = compute_metrics(view, subject)

    # 定位不可靠时仍然把指标算出来（便于排查），但标记 result_usable=False，
    # 由调用方与界面决定不给结论。理由见 locate_subject 的说明。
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

    # 只在传入参考分布时评分；拟合阶段不传 ref，只输出原始指标。
    if ref:
        out["scoring"] = score_against_reference(values, ref)
    return out


# ---------------------------------------------------------------- 批处理


def load_healthy_paths() -> tuple:
    """从 manifest 取出所有健康样本，并区分真实与合成来源。

    返回 ([(路径, 是否真实), ...], 异常路径列表)。

    为什么要区分来源：真实拍摄与受控合成的数据分布差异极大，实测在合成数据
    上标定的参考分布直接用于真实照片，误报率高达 44%。这两类数据绝不能混在
    一起做标定，否则指标既不代表真实性能、也不代表合成性能，两头不靠。
    """
    manifest = common.read_json(C.MANIFEST, default={}) or {}
    healthy, abnormal = [], []
    for rec in manifest.get("records", []):
        # 只取体态通道。这一条是修真 bug 时加的，起因很严重：
        # D2 数据接入后，manifest 里有 2404 条 label=healthy 的**鸡粪便**记录，
        # 而本函数只看 label 不看通道，把这些粪便图当成了「健康鹦鹉照片」，
        # 于是 M1 的参考分布里混进 2404 张粪便图，误报率立刻失去意义，
        # 同时 M1 的耗时从 20 秒涨到几分钟。
        # 通道与数据层是两回事，这里必须按通道过滤，不能只看标签。
        if rec.get("channel", C.CHANNEL_POSTURE) != C.CHANNEL_POSTURE:
            continue
        p = os.path.join(C.ROOT, rec.get("path", ""))
        # manifest 里的路径按项目根拼接后必须确认文件存在，否则跳过。
        if not os.path.exists(p):
            continue
        label = rec.get("label", "healthy")
        # 只有 source == "REAL" 才算真实拍摄，缺字段或其它来源一律按合成处理。
        is_real = rec.get("source") == "REAL"
        if label == "healthy":
            healthy.append((p, is_real))
        elif label == "abnormal":
            abnormal.append(p)
    return healthy, abnormal


def max_z(scoring: dict) -> float:
    """取所有指标 z 分数的最大值作为单一判别分数。

    为什么用「最大 z」而不是「有几个指标越界」：若对 6 个指标分别用 z>=1.1
    判定，再要求「至少一个越界即报警」，则单个健康样本有 6 次独立触发机会。
    正态下一个指标单侧 1.1σ 的越界概率约 13.5%，六个指标全都不越界的概率
    只有 (1-0.135)^6 ≈ 40%，误报率就被抬到 60% 左右——实测正是 38%~50%。
    这属于典型的「多重比较」问题，不是方法本身不行。

    改为先对各指标取最大 z，只做一次判定，就把比较次数归一成一次，
    阈值也就可以直接用健康样本的分布分位来定，含义清晰、可复现。
    """
    # 无结果或没有指标时给 0.0，后续阈值判定不会触发。
    if not scoring or not scoring.get("metrics"):
        return 0.0
    return max(d.get("z", 0.0) for d in scoring["metrics"].values())


def select_threshold_from_healthy(fit_healthy_scored, target_far: float = 0.05) -> dict:
    """用健康标定样本的 max-z 分布定阈值。

    取 95 分位意味着把误报率设计控制在 5%。选择「控制误报」而不是
    「最大化 F1」，理由来自部署场景：主人拿手机随手一拍就报警的工具没人会用，
    而漏判的代价由「建议观察」这一档来兜底——只要接近阈值就提示留意，
    不必等到越线才算。

    注意这个函数只接收健康样本。单类范式下没有负类，因此不存在 F1、
    敏感度这类需要两类样本才能计算的指标，阈值只能由健康分布本身确定。
    """
    # 每个样本只贡献一个 max-z，阈值是这批 max-z 的 1 - target_far 分位。
    zs = [max_z(r["scoring"]) for r in fit_healthy_scored]
    if not zs:
        # 无样本时退回 config 默认阈值，n=0 让调用方能看出阈值未经标定。
        return {"threshold_far": C.M1_Z_THRESHOLD, "target_far": target_far, "n": 0}

    zs_sorted = np.sort(np.asarray(zs, dtype=float))
    # target_far=0.05 对应 95 分位；q 先夹到 0~100，防止非法比例。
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
    """按指定阈值重新统计越界指标个数。

    score_against_reference 在算 z 时用的是 config 里的默认阈值，但选阈值时
    需要对同一批 z 值换不同门槛重算，因此这里直接读 z 而不读 exceeded 标记。
    """
    # 待确认：文档称「算 z 时用 config 默认阈值」，但 z 计算本身不用阈值，
    # 只有 score_against_reference 的 exceeded 标记用了 M1_Z_THRESHOLD。
    n = 0
    for _k, d in metric_details.items():
        if d.get("z", 0.0) >= threshold:
            n += 1
    return n


def _predict(scored, threshold: float) -> list:
    """按给定阈值把样本判成 0/1。"""
    return [1 if count_flags(r["scoring"]["metrics"], threshold) > 0 else 0
            for r in scored]


def _pick_samples(scored, threshold: float, per_group: int = 6) -> list:
    """挑出用于展示的样本。

    这里刻意不取前 N 条，原因有两条：
    一是测试集按「先健康、后异常」拼接，取前 N 条会清一色是健康样本，
    摘要里的「部位归因示例」会完全为空；
    二是异常样本内部又按部位类型成组排列，取前 N 条只会展示同一类异常。
    这两种问题都不会报错，只会让输出看起来正常、实际什么都没展示。

    改为分组抽样，并在每组内按命中部位去重，保证各类异常都能被看到。
    """
    def flagged(r):
        """返回样本在给定阈值下是否被判定为报警。"""
        return max_z(r["scoring"]) >= threshold

    def hit_parts(r):
        """返回样本越界指标所属部位的去重排序元组，用作分组去重键。"""
        return tuple(sorted({
            C.M1_METRIC_PART.get(k, "unknown")
            for k, d in r["scoring"]["metrics"].items() if d["z"] >= threshold
        }))

    # 四组顺序：异常报警、异常未报警、健康报警、健康未报警；
    # 每组最多取 per_group 条，尽量让摘要同时展示命中与未命中的样例。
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
        # 第一轮：每种部位组合各取一条
        for r in group:
            if len([x for x in picked if x in group]) >= per_group:
                break
            key = hit_parts(r)
            if key and key in seen_parts:
                continue
            seen_parts.add(key)
            picked.append(r)
        # 第二轮：不足时补足，不再去重
        for r in group:
            if len([x for x in picked if x in group]) >= per_group:
                break
            if r not in picked:
                picked.append(r)

    # 摘要字段按调用方传入的 threshold 重新统计越界，不直接复用 scoring 的 flags。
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
    """按单类范式跑一遍 M1：只用健康样本建模，只报告误报率。

    这个函数的方法论取向必须讲清楚，因为它与常见的「二分类」评估完全不同。

    判病范式：本项目把「是否生病」重新表述为「各部位相对正常状态偏离了多少」。
    也就是说，模型只学「正常长什么样」，偏离正常模型即标记异常。这样做的前提
    是训练数据全部是健康鹦鹉——这正是我们手上的数据现状（97 张真实健康照片）。

    为什么不用二分类：真实家养鹦鹉的患病照片涉及隐私与伦理，难以收集；而没有
    病鸟样本就无法训练二分类器，即使造出合成病图，测出来的也只是「能否识别人造
    扰动」，不是真实检出能力。单类范式绕开了这个死结。

    评估口径：既然只有健康样本，唯一能如实测量的指标就是**误报率**——把健康
    鹦鹉误判为异常的比例。项目不报告召回率，也不报告 AUC（AUC 需要正负两类）。
    这是主动选择的诚实，而不是遗漏。报告与 PPT 中会明确写这一点。

    数据划分：97 张真实照片按固定种子拆成两半，一半标定参考分布与阈值，
    另一半完全不参与任何参数确定，只用于评估。若不拆，阈值与评估共用同一批
    数据，误报率会被系统性低估，那样测出来的数字没有意义。
    """
    if verbose:
        con.section("传统视觉指标")

    healthy, abnormal = load_healthy_paths()
    if not healthy:
        if verbose:
            con.warn("manifest 中没有可用健康样本，先运行 data/build_dataset.py")
        return {"module": "m1", "ok": False, "reason": "无可用健康样本"}

    # 真实与合成分开统计，避免混口径报数
    real_paths = [p for p, is_real in healthy if is_real]
    syn_paths = [p for p, is_real in healthy if not is_real]
    # 待确认：真实照片达到 20 张才作为标定域，这一门槛的依据未在本模块说明。
    is_real_domain = len(real_paths) >= 20

    # 优先用真实照片。真实数据不足时才退回合成数据，并在结果里标明来源。
    pool = real_paths if is_real_domain else (real_paths or syn_paths)
    domain = "REAL" if is_real_domain else "SYNTHETIC"

    # 待确认：真实照片不足 20 张但非空时，pool 仍是 real_paths，domain 却标为
    # SYNTHETIC，与上方「在结果里标明来源」的说明不一致。
    # 固定随机种子打乱后按 DEMO_TRAIN_RATIO 切分，保证标定集与评估集不重叠。
    rng = np.random.RandomState(C.SEED)
    idx = np.arange(len(pool))
    rng.shuffle(idx)
    # n_fit 先按比例取整且不少于 2，样本多于 1 张时再压到最多 len-1，确保评估集非空。
    n_fit = max(2, int(round(len(pool) * C.DEMO_TRAIN_RATIO)))
    n_fit = min(n_fit, len(pool) - 1) if len(pool) > 1 else len(pool)
    fit_paths = [pool[i] for i in idx[:n_fit]]
    test_paths = [pool[i] for i in idx[n_fit:]]

    # 第一步：只用标定集拟合参考分布
    # 注意这里必须过滤 result_usable。定位失败的样本，其部位框是错的，
    # 从这个框里算出的指标不代表该部位的真实状态。把它放进拟合集会污染
    # 参考分布的均值与标准差，进而拖垮整个阈值。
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

    # 第二步：用标定集自身的 max-z 分布定阈值，把误报率设计控制在 5%
    fit_scored = []
    for p in fit_paths:
        r = analyze(p, ref)
        if r.get("ok") and r.get("result_usable", True):
            fit_scored.append(r)
    threshold_info = select_threshold_from_healthy(fit_scored)
    thr = threshold_info["threshold_far"]

    # 第三步：在完全独立的评估集上测误报率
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

    # 误报率必须带置信区间。27 张里 0 次报警不等于误报率为 0，
    # 只等于「有很大把握说它低于某个上界」。点值单报会误导读者，
    # 也会在答辩时被一句「样本才 27 张」直接问倒。
    far_ci = metrics.proportion_ci(n_alarm, len(eval_scored))

    # 各指标在评估集上的越界次数，用来看哪个部位最容易误报
    # 退化指标的 z 恒约为 0，越界次数必然为 0；这里标出来，
    # 以免读者把「0 次误报」误读成「该指标表现很好」。
    per_metric_far = {}
    for k in C.M1_METRIC_DIRECTION:
        # 用 get(..., {}).get("z", -1e9) 处理缺失指标：缺项给极低分，绝不计为报警。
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
        # 用 v == v 过滤 NaN；空列表说明该指标在评估集上全部缺失，跳过。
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
        # 退化指标必须显式上报：报告与界面要能读到「哪个指标存在但无效、
        # 为什么」，否则读者会以为全部指标都在参与判定。
        "degenerate_metrics": sorted(k for k, v in ref.items() if v.get("degenerate")),
        "n_effective_metrics": len([k for k, v in ref.items() if not v.get("degenerate")]),
        "degenerate_rule": ("四分位距/中位数 < %.4f 判为退化指标，"
                            "该指标不参与 max-z 判定" % C.M1_DEGENERATE_REL_IQR),
        "per_metric_far": per_metric_far,
        "per_metric_stats": per_metric_stats,
        "samples": [
            {
                "path": r["path"],
                # 单类范式下评估集全部来自健康池，标签恒为 healthy；
                # 这里不再从 analyze 的返回值取，是因为那个函数只负责算指标，
                # 不关心样本属于哪个集合，让它携带标签反而会混淆职责。
                "label": "healthy",
                "parts": parts_from_flags(
                    [k for k, d in r["scoring"]["metrics"].items() if d["z"] >= thr]),
                "max_z": max_z(r["scoring"]),
                "values": r["metrics"],
            }
            for r in eval_scored
        ],
        # 若存在合成异常样本，把它们作为「受控参考」单列，不并入主指标
        "synthetic_abnormal_note": (
            "合成异常样本 %d 张仅作管线连通性验证，不参与误报率统计，"
            "也不构成真实检出能力的证据" % len(abnormal)) if abnormal else "",
    }

    if save_result:
        # save_result 为真时写 m1_result.json 并保存若干张部位框叠加图；两项都是磁盘副作用。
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
    """保存几张带部位框的可视化图。

    单类范式下没有「判对」「判错」之分，因为所有样本都是健康的。
    因此选取时就按「报警」与「未报警」两类各取若干：报警的那几张能看出
    是哪个部位框导致误报，未报警的能看出正常情况下部位框落在哪里。
    这两类放在一起看，最便于判断部位框本身定得准不准。
    """
    # 可视化是辅助产物：没有样本就直接返回，不生成空文件。
    if not scored:
        return

    def flagged(r):
        """返回样本在给定阈值下是否被判定为报警。"""
        return max_z(r["scoring"]) >= threshold

    picked = [r for r in scored if flagged(r)][:limit // 2]
    picked += [r for r in scored if not flagged(r)][:limit - len(picked)]
    if not picked:
        picked = scored[:limit]

    for r in picked:
        # analyze 的结果不携带图像，因此按相对路径重新读图并再跑一次预处理。
        bgr = imio.imread(os.path.join(C.ROOT, r["path"]))
        if bgr is None:
            continue
        proc, mid = m0.prepare(bgr)
        # 在副本上画框，避免改动 prepare 返回的图像对象。
        vis = proc.copy()
        for name, box in r["boxes"].items():
            x1, y1, x2, y2 = box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(vis, name, (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        # 文件名用 alarm/ok 标签 + 路径哈希，避免中文路径与重名冲突；同名会被覆盖。
        tag = "alarm" if flagged(r) else "ok"
        name = "%s_%s.png" % (tag, common.stable_hash(r["path"], 8))
        imio.imwrite(os.path.join(C.VIS_DIR, "m1", name), vis)


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M1 传统视觉指标 · 单独运行")
    run()
