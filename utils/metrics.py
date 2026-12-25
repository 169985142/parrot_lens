# -*- coding: utf-8 -*-
"""评估指标计算。

只实现阶段一真正用得上的几个，其余等对应模块落地时再补。宁可少写，
也不预先实现一堆没有调用方的函数——那样既无法验证，也会误导阅读者。
"""

from __future__ import annotations

import numpy as np


def confusion_counts(y_true, y_pred, positive=1) -> dict:
    """统计二分类的 TP / FP / TN / FN。

    positive 指定哪一类算正类。本项目把「异常」当正类，因为我们更关心
    能不能找出病鸟，而不是把健康的判成健康。
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    pos = int(positive)
    tp = int(np.sum((y_true == pos) & (y_pred == pos)))
    fp = int(np.sum((y_true != pos) & (y_pred == pos)))
    tn = int(np.sum((y_true != pos) & (y_pred != pos)))
    fn = int(np.sum((y_true == pos) & (y_pred != pos)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_div(a: float, b: float) -> float:
    """安全除法：分母为 0 时返回 0.0，避免指标计算因除零中断。"""
    return float(a) / float(b) if b else 0.0


def binary_metrics(y_true, y_pred, positive=1) -> dict:
    """由混淆计数派生常用指标。

    本任务里敏感度（召回）比特异度重要：漏掉一只病鸟的代价，远高于把一只
    健康鸟误判为需要观察。因此验收标准里敏感度的门槛定得比特异度高。
    """
    c = confusion_counts(y_true, y_pred, positive)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    total = tp + fp + tn + fn
    # 指标口径：accuracy=(TP+TN)/N；sensitivity（召回）=TP/(TP+FN)；
    # specificity=TN/(TN+FP)；precision=TP/(TP+FP)；F1=2TP/(2TP+FP+FN)；
    # false_alarm_rate（误报率）=FP/(FP+TN)。
    # 任一分母为 0（如没有正类样本）时，对应指标由 _safe_div 记为 0.0。
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n": total,
        "accuracy": _safe_div(tp + tn, total),
        "sensitivity": _safe_div(tp, tp + fn),
        "specificity": _safe_div(tn, tn + fp),
        "precision": _safe_div(tp, tp + fp),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "false_alarm_rate": _safe_div(fp, fp + tn),
    }


def roc_auc(y_true, scores) -> float:
    """用秩和公式计算 AUC，不依赖 sklearn，避免为单一指标引入依赖。

    并列分数取平均秩，这是 Mann-Whitney U 统计量的标准处理方式，
    否则同一分数被任意排序会得到不一致的 AUC。
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if y_true.size == 0 or y_true.min() == y_true.max():
        # 样本为空或标签只有一类时没有正负样本对，AUC 无定义，返回 NaN 而不是 0.5
        return float("nan")

    # 秩和公式：AUC = (正类秩和 - n_pos(n_pos+1)/2) / (n_pos * n_neg)；
    # 等价于「随机取一正一负两个样本，正类得分更高的概率」。
    order = np.argsort(scores, kind="mergesort")
    # mergesort 为稳定排序，保证并列分数的相对顺序固定、结果可复现
    ranks = np.empty(scores.size, dtype=float)
    sorted_scores = scores[order]

    i = 0
    # 并列分数共享平均秩（1-based）：(起始秩 + 结束秩) / 2
    while i < sorted_scores.size:
        j = i
        while j + 1 < sorted_scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        # 只按「1 为正、0 为负」统计；转换后缺任一类则 AUC 无定义
        return float("nan")

    sum_pos = float(np.sum(ranks[y_true == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def iou_xywh(box_a, box_b) -> float:
    """两个 (x, y, w, h) 框的交并比。检测与分割都要用。"""
    # 先把 (x, y, w, h) 换算成左上角与右下角坐标
    ax, ay, aw, ah = [float(v) for v in box_a]
    bx, by, bw, bh = [float(v) for v in box_b]
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    # 无重叠时交集宽高为负，需要截为 0
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    # 并集 = 两框面积和 - 交集；两框都是零面积时 _safe_div 返回 0.0
    union = aw * ah + bw * bh - inter
    return _safe_div(inter, union)


def percentile(values, q: float) -> float:
    """按给定分位取数，用于生成「超出 95% 分位」这类可复核证据。"""
    arr = np.asarray(values, dtype=float).ravel()
    # 非有限值（NaN/±Inf）不参与分位计算；过滤后为空则返回 NaN
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    # q 的刻度是 0~100（与 numpy.percentile 一致），不是 0~1
    return float(np.percentile(arr, q))


def proportion_ci(successes: int, total: int, confidence: float = 0.95) -> dict:
    """比例指标的置信区间，用 Wilson 区间。

    为什么必须给区间而不是只给点值：本项目在 27 张评估照片上测得 0 次误报，
    若直接写「误报率 0%」，这个说法在统计上是错误的——真实误报率只是
    很可能很低，不是等于零。样本越少、成功次数越靠边，点值的误导性越大。

    用 Wilson 而不是 Wald 区间，原因是 Wald 在 p=0 处退化成一个零宽区间，
    也就是「0/27 就是 0%」，这正是我们要避免的错误结论。Wilson 在极端比例
    下仍然给出合理的非零上界。

    另附「三倍法则」的粗略上界 3/n，作为与文献口径对照的参考值。
    """
    n = int(total)
    k = int(successes)
    if n <= 0:
        # 样本数为 0 时无法定义区间，所有字段返回 NaN
        return {"p": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": 0, "rule_of_three": float("nan")}

    # 标准正态分位，只实现常用的几个，避免为一个数引入 scipy
    z_table = {0.90: 1.6448536269514722, 0.95: 1.959963984540054,
               0.99: 2.5758293035489004}
    # 未收录的置信水平按 95% 处理，不因查不到表而抛异常
    z = z_table.get(round(confidence, 2), 1.959963984540054)

    p = k / float(n)
    # Wilson 区间：中心与半宽先按 (1 + z²/n) 收缩，再把端点截断到 [0, 1]
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)

    return {
        "p": p,
        "lo": float(lo),
        "hi": float(hi),
        "n": n,
        "k": k,
        "confidence": confidence,
        # 三倍法则：当观察到的失败次数为 0 时，真实比例的 95% 上界约 3/n。
        # 它比 Wilson 更粗，但在小样本零事件场景下是常用的口头判据，
        # 一并给出便于交叉核对。
        "rule_of_three": (3.0 / n) if k == 0 else float("nan"),
    }
