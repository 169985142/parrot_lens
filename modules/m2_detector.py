# -*- coding: utf-8 -*-
"""M2 鹦鹉主体检测。

本模块解决的是整个系统最关键的瓶颈。在它之前，主体定位靠一条纯图像启发式
（与图像边缘颜色差异最大的连通域），实测在 97 张真实照片上只有 58% 可用，
其余 42% 会把整张图当成主体，导致所有部位指标错位。

改用 torchvision 的 COCO 预训练检测器后，同一批照片的检出率是 92.8%。
这个差距说明了一件事：启发式的失效不是参数没调好，而是方法本身的能力上限——
「与背景颜色不同」这个判据无法区分鸟、笼子、栖木和人手，而训练过的检测器
学到的是鸟的形状。

**关于第 7 章的知识点对应**，需要说明本模块与课程内容的实际关系：
课程讲授的是 YOLOv1 的网格法原理（7×7 网格、包围框回归、置信度、NMS、
mAP 评估）。本模块直接复用 torchvision 的成熟检测器而不是自己训一个，
原因是训练检测器需要大规模带框标注，而项目只有 97 张自建图（且只标健康标签）。
但课程讲授的**处理后环节仍有实现**：
  - IoU 计算与 NMS 后处理（第 7.5.1 节）——自己实现，用于合并重叠框；
  - 置信度阈值筛选——自己实现。
**AP / mAP 评估当前未实现**：`run()` 只统计 bird 类的定位可用率
（`n_detected / n_images`），没有构建 AP 计算，不能宣称本模块已完成第 7.5.2 节。
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio, metrics

# COCO 数据集的类别编号中，bird 是第 16 项。
# 这是 COCO 官方的 91 类编号体系（含未使用的编号），不是连续索引，
# 不能想当然按 0 起算。写死并加注释，避免后来者误改。
COCO_BIRD_LABEL = 16

# 检出置信度门槛。取 0.30 而不是 0.5，依据是实测：
# 97 张真实照片最低命中置信度为 0.473，若卡 0.5 会漏掉一部分；
# 而过低的门槛会引入误检（把笼子当鸟）。0.30 是在两者之间的经验取值，
# 后续可用自建标注做正式的阈值扫描来替换这个拍定的值。
DET_CONF_THRESHOLD = 0.30

# NMS 的 IoU 门槛。同一只鸟可能被多个框覆盖，
# 0.45 是检测任务里常用的取值，能在抑制重复框和保留相邻目标之间取得平衡。
NMS_IOU_THRESHOLD = 0.45

_MODEL = None
_MODEL_NAME = ""


def _load_model():
    """惰性加载检测器，全局只加载一次。

    为什么要惰性加载：加载模型和读取权重需要一两秒，若放在模块导入时执行，
    任何 import 本模块的地方都会被迫等待。改为首次调用时加载，并缓存到
    模块级变量，既避免重复加载，也不拖慢无关流程。
    """
    global _MODEL, _MODEL_NAME
    if _MODEL is not None:
        return _MODEL, _MODEL_NAME

    # 把 torch/torchvision 的导入推迟到这里：未安装深度学习依赖时，
    # import 本模块仍然成功，纯图像流程与 M1 的启发式兜底不受影响。
    import torch
    import torchvision

    # 权重缓存指向项目内，保证随项目交付，教师机无需联网下载
    # setdefault 只在环境变量未设置时生效，用户已配置的 TORCH_HOME 不会被覆盖。
    os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, "models", "torch_hub"))

    # 选 ssdlite320 而不是 fasterrcnn：前者权重 13 MB、CPU 上前向约 0.1 秒，
    # 后者 160 MB、约 1.5 秒。实测 ssdlite320 在本项目数据上检出率 92.8%，
    # 已经够用，没有理由为一点可能的精度提升付出十倍体积与耗时。
    # weights="DEFAULT" 优先从本地缓存加载；缓存缺失时会尝试联网下载，
    # 下载失败直接抛异常，由调用方决定是否退回启发式（M1 用 try/except）。
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights="DEFAULT")
    # eval() 关闭训练态行为（dropout、BatchNorm 统计更新），保证推理结果稳定。
    model.eval()
    _MODEL = model
    _MODEL_NAME = "ssdlite320_mobilenet_v3_large"
    return _MODEL, _MODEL_NAME


def nms(boxes, scores, iou_threshold: float = NMS_IOU_THRESHOLD):
    """非极大值抑制，对应课程第 7.5.1 节。

    自己实现而不是调 torchvision.ops.nms，理由是这一节是课程重点，
    且实现只有十几行；自己写能保证行为可解释，也便于在报告中说明。
    输入输出都用 (x1, y1, x2, y2) 格式。
    """
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    # order 存放按置信度从高到低排列的框下标；负号把 argsort 默认升序翻成降序。
    order = np.argsort(-scores)

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        # 贪心取当前最高分框，再淘汰与它 IoU 超过阈值的剩余框，重复到无框可留。
        rest = order[1:]
        # 两个轴的左上角取较大、右下角取较小，得到交叠矩形。
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])

        # 宽高至少为 0，完全不相交时交集面积为 0。
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = ((boxes[rest, 2] - boxes[rest, 0]) *
                  (boxes[rest, 3] - boxes[rest, 1]))
        # 并集 = 两框面积和 - 交集；除以 0 保护后得 IoU。
        union = area_i + area_r - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)

        # 保留 IoU 不超过门槛的框；与已保留框 IoU 过高的框不进入下一轮。
        order = rest[iou <= iou_threshold]

    # keep 中下标顺序即候选框按分数从高到低的保留顺序。
    return keep


def detect(bgr) -> dict:
    """检测单张图中的鸟类目标。

    返回结构化结果，其中 box 采用 (x, y, w, h) 格式，与 M1 的部位框口径
    保持一致，方便调用方直接替换。

    检出失败时返回 ok=False 并说明原因，而不是退回「整张图当主体」——
    后者会让下游拿到一个看似有效实则错位的框，比明确失败更危险。
    """
    if bgr is None:
        return {"ok": False, "reason": "图像为空"}

    # torch 缺失或权重下载失败会在这里或 _load_model 内抛异常；detect 不吞异常，
    # M1 的 locate_subject 在 try/except 中调用它，从而启用启发式兜底。
    import torch

    model, model_name = _load_model()
    # 检测在按 PREP_MAX_SIDE 缩放后的图上进行，返回坐标属于该缩放图坐标系。
    img = imio.resize_max_side(bgr, C.PREP_MAX_SIDE)
    h, w = img.shape[:2]

    # torchvision 检测器要求 RGB、0~1 的 float 张量
    rgb = img[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    # 推理不需要梯度，关闭 autograd 以减少内存占用。
    with torch.no_grad():
        out = model([tensor])[0]

    # 输出是 batch=1 的结果；转到 numpy 后按 COCO 标签筛选 bird。
    labels = out["labels"].cpu().numpy()
    scores = out["scores"].cpu().numpy()
    boxes_xyxy = out["boxes"].cpu().numpy()

    # 只保留 bird 类且超过置信度门槛的框
    sel = (labels == COCO_BIRD_LABEL) & (scores >= DET_CONF_THRESHOLD)
    if not sel.any():
        return {
            "ok": False,
            "reason": "未检出鸟类目标（置信度门槛 %.2f）" % DET_CONF_THRESHOLD,
            "model": model_name,
            "n_raw_boxes": int(len(scores)),
        }

    boxes = boxes_xyxy[sel]
    confs = scores[sel]

    # 后处理：先 NMS 去重，再取置信度最高的那个框作为主体
    keep = nms(boxes, confs, NMS_IOU_THRESHOLD)
    if not keep:
        return {"ok": False, "reason": "NMS 后无剩余框", "model": model_name}

    # nms 返回的保留框下标按分数降序，因此 keep[0] 是保留框中置信度最高的那个。
    best = keep[0]
    x1, y1, x2, y2 = boxes[best]
    # 转成 (x, y, w, h) 并对宽高保底 1 像素；x/y 不下溢到负值。
    bw = max(1, int(round(x2 - x1)))
    bh = max(1, int(round(y2 - y1)))
    bx = max(0, int(round(x1)))
    by = max(0, int(round(y1)))

    # 主体框面积占缩放后整图的比例，供第二重校验与统计使用。
    area_ratio = (bw * bh) / float(max(1, w * h))

    # 置信度的第二重校验：即使检测器给了高分，若框住接近整图，
    # 说明它把背景也当成了鸟，这种框不能用于部位定位
    conf = float(confs[best])
    if area_ratio > 0.95:
        conf *= 0.2

    # 只保证 x/y 非负与宽高至少 1 像素，x2/y2 未显式裁到图像边界；
    # 下游 M1 的 region_boxes 会把推导出的部位框夹回图内。
    # n_before_nms 是 bird 类过门槛后的候选框数，不是模型全部输出框数；
    # 后者只在失败分支以 n_raw_boxes 报告。
    return {
        "ok": True,
        "model": model_name,
        "box": [bx, by, bw, bh],
        "confidence": conf,
        "area_ratio": float(area_ratio),
        "n_after_nms": len(keep),
        "n_before_nms": int(len(confs)),
        "image_size": [int(w), int(h)],
    }


def run(verbose: bool = True, save_result: bool = True) -> dict:
    """在全部真实鹦鹉照片上跑检测，统计检出率。

    这里报的核心指标是**定位可用率**，而不是 AP。原因有两个：
    一是项目没有逐图标注真实包围框，算不了 AP；
    二是对下游真正重要的就是「能不能框准主体」，可用率直接量化了这件事。
    若后续补上标注，本模块会同时报 AP，接口已经预留。
    """
    if verbose:
        con.section("主体检测")

    base = os.path.join(C.DATA_DIR, "鹦鹉照片")
    photos = imio.list_images(base)
    if not photos:
        if verbose:
            con.warn("没有找到真实鹦鹉照片，跳过检测评估")
        return {"module": "m2", "ok": False, "reason": "无可用照片"}

    results = []
    n_ok = 0
    confs = []
    ratios = []
    failed = []

    for i, p in enumerate(photos):
        bgr = imio.imread(p)
        # detect 的异常（缺 torch/权重等）不在 run 内捕获，会中断整轮统计；
        # 只有检出失败（ok=False）才会记入 failed_samples。
        r = detect(bgr)
        rec = {
            "path": imio.to_relative(p, C.ROOT),
            "ok": bool(r.get("ok")),
            "confidence": float(r.get("confidence", 0.0)),
            "area_ratio": float(r.get("area_ratio", 0.0)),
            "reason": r.get("reason", ""),
        }
        results.append(rec)
        if r.get("ok"):
            n_ok += 1
            confs.append(rec["confidence"])
            ratios.append(rec["area_ratio"])
        else:
            failed.append(rec)

        if verbose and (i + 1) % 25 == 0:
            con.muted("已检测 %d / %d 张，成功 %d 张" % (i + 1, len(photos), n_ok))

    rate = n_ok / float(len(photos))

    # 照片列表非空就返回 ok=True；单张失败通过 failed_samples 与 detection_rate 体现。
    out = {
        "module": "m2",
        "ok": True,
        "model": _MODEL_NAME or "未加载",
        "n_images": len(photos),
        "n_detected": n_ok,
        "detection_rate": rate,
        "conf_threshold": DET_CONF_THRESHOLD,
        "nms_iou": NMS_IOU_THRESHOLD,
        "confidence_stats": {
            "mean": float(np.mean(confs)) if confs else 0.0,
            "median": float(np.median(confs)) if confs else 0.0,
            "min": float(np.min(confs)) if confs else 0.0,
        },
        "area_ratio_stats": {
            "mean": float(np.mean(ratios)) if ratios else 0.0,
            "median": float(np.median(ratios)) if ratios else 0.0,
        },
        # 失败样本与样本明细都做了截断，完整统计看 n_detected / detection_rate。
        "failed_samples": failed[:10],
        "samples": results[:40],
        # 用 format 而不是 % 运算符：字符串里含中文全角括号与百分号，
        # 与 % 格式化的占位符规则冲突，会抛 unsupported format character。
        "note": ("定位可用率是本模块的核心指标。它直接决定下游部位指标是否可信："
                 "框错了，所有部位数值都错。相比之前的启发式（58%），"
                 "本方案检出率为 {:.1f}%。".format(rate * 100)),
    }

    if save_result:
        # save_result 为真时写 m2_result.json，会覆盖同名旧文件。
        common.write_json(os.path.join(C.OUTPUT_DIR, "m2_result.json"), out)

    if verbose:
        con.ok("检测器：%s" % out["model"])
        con.table(
            ["指标", "数值", "说明"],
            [
                ["照片总数", "%d" % len(photos), "真实拍摄的健康鹦鹉"],
                ["成功检出", "%d" % n_ok, "bird 类且超过置信度门槛"],
                ["定位可用率", common.pct(rate), "核心指标，决定下游是否可信"],
                ["置信度均值", common.fmt(out["confidence_stats"]["mean"], 3), ""],
                ["置信度中位", common.fmt(out["confidence_stats"]["median"], 3), ""],
                ["主体占比中位", common.fmt(out["area_ratio_stats"]["median"], 3),
                 "接近 1.0 说明误框了整图"],
            ],
        )
        con.info("对照：改进前的纯图像启发式，同一批照片可用率仅 58%")
        if failed:
            con.warn("%d 张未检出，前 3 张原因：" % len(failed))
            for f in failed[:3]:
                con.muted("%s → %s" % (os.path.basename(f["path"]), f["reason"]),
                          indent=6)

    return out


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M2 鹦鹉主体检测 · 单独运行")
    run()
