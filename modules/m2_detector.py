# -*- coding: utf-8 -*-
"""
本模块负责鹦鹉主体检测，解决的是整个系统最关键的瓶颈。

在它之前，主体定位用的是一条纯图像启发式方法——即找与图像边缘颜色差异最大的那块连通区域（连通域就是一块像素连在一起的区域）。实测在 97 张真实照片上只有 58% 可用，其余 42% 会把整张图都当成主体，导致后续所有部位指标全部错位。

改用 torchvision（PyTorch 的视觉工具库）提供的 COCO 预训练检测器后，同一批照片的检出率达到了 92.8%。这个差距说明：启发式的失效不是参数没调好，而是方法本身的能力上限——"与背景颜色不同"这个判据无法区分鸟、笼子、栖木和人手，而经过训练的检测器学到的是鸟的形状特征。

**关于第 7 章的知识点对应**，需要说明本模块与课程内容的实际关系：
课程讲授的是 YOLOv1（一种把检测当作网格分类来做的一阶段目标检测方法）的网格法原理（把图片划分成 7×7 网格、预测包围框、置信度、NMS 非极大值抑制、mAP 评估，即 mean Average Precision 平均精度均值，是目标检测常用的综合评分）。本模块直接复用 torchvision 里现成的检测器，而不是自己训练一个，原因是训练检测器需要大规模带框标注数据，而项目只有 97 张自建图（且只标了健康标签）。但课程讲授的**处理后环节仍有实现**：
- IoU 计算与 NMS 后处理（第 7.5.1 节）——自己实现，用于合并重叠框；
- 置信度阈值筛选——自己实现。
**AP / mAP 评估当前未实现**：`run()` 只统计 bird 类的定位可用率（`n_detected / n_images`），没有构建 AP 计算，不能宣称本模块已完成第 7.5.2 节。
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

# COCO 数据集的类别编号中，bird 是第 16 项。这里的 COCO 是一个包含 80 个常见物体类别的大型标注数据集，广泛用于目标检测任务；它的官方编号体系有 91 个编号（其中部分编号未使用），所以不是从 0 开始的连续索引，不能想当然按 0 起算。把这个值写死并加注释，是为了避免后来者误改。
COCO_BIRD_LABEL = 16

# 检出置信度门槛，即检测器对"这是鸟"这个判断的最低信心分数，低于此分数的检测结果会被丢弃。取 0.30 而不是常见的 0.5，依据是实测：97 张真实照片最低命中置信度为 0.473，若卡 0.5 会漏掉一部分；而过低的门槛会引入误检（把笼子当鸟）。0.30 是在两者之间的经验取值，后续可用自建标注做正式的阈值扫描来替换这个拍定的值。
DET_CONF_THRESHOLD = 0.30

# NMS（非极大值抑制）的 IoU 门槛。IoU 是衡量两个框重叠程度的指标，值为交集面积除以并集面积。同一只鸟可能被检测器输出多个重叠框，0.45 是检测任务里常用的取值，能在抑制重复框和保留相邻目标之间取得平衡。
NMS_IOU_THRESHOLD = 0.45

_MODEL = None
_MODEL_NAME = ""


def _load_model():
    """
    惰性加载检测器，全局只加载一次。"惰性加载"意思是不在模块被导入时立刻执行，而是等到第一次真正调用时才去做。

    为什么要这样做：加载模型和读取权重需要一两秒，若放在模块导入时执行，任何 import 本模块的地方都会被迫等待。改为首次调用时加载，并缓存到模块级变量（即保存在模块顶层的变量中），既避免重复加载，也不拖慢无关流程。
    """
    global _MODEL, _MODEL_NAME
    if _MODEL is not None:
        return _MODEL, _MODEL_NAME

    # 把 torch/torchvision 的导入推迟到这里：未安装深度学习依赖时，import 本模块仍然成功，纯图像流程与 M1 的启发式兜底不受影响。
    import torch
    import torchvision

    # 权重缓存指向项目内部目录，保证随项目一起交付，教师机无需联网下载。setdefault 只在环境变量未设置时才生效，用户已经自行配置的 TORCH_HOME 不会被覆盖。
    os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, "models", "torch_hub"))

    # 选 ssdlite320 而不是 fasterrcnn：前者是轻量级检测器，权重仅 13 MB、CPU 上前向推理约 0.1 秒；后者权重 160 MB、约 1.5 秒。实测 ssdlite320 在本项目数据上检出率 92.8%，已经够用，没有理由为一点可能的精度提升付出十倍体积与耗时。weights="DEFAULT" 优先从本地缓存加载；缓存缺失时会尝试联网下载，下载失败直接抛异常，由调用方决定是否退回启发式（M1 用 try/except 捕获）。
    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights="DEFAULT")
    # eval() 将模型切换到推理模式，关闭训练态行为（dropout——训练时随机丢弃一部分神经元的做法、BatchNorm——按批把特征标准化的层），保证推理结果稳定。
    model.eval()
    _MODEL = model
    _MODEL_NAME = "ssdlite320_mobilenet_v3_large"
    return _MODEL, _MODEL_NAME


def nms(boxes, scores, iou_threshold: float = NMS_IOU_THRESHOLD):
    """
    非极大值抑制（NMS），对应课程第 7.5.1 节。它的作用是：当检测器对同一个目标输出了多个重叠框时，只保留最可靠的那个，去掉其余重复的。

    自己实现而不是调 torchvision.ops.nms，理由是这一节是课程重点，且实现只有十几行；自己写能保证行为可解释，也便于在报告中说明。输入输出都用 (x1, y1, x2, y2) 格式，即左上角和右下角坐标。
    """
    if len(boxes) == 0:
        return []

    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    # order 存放按置信度从高到低排列的框下标；负号把 argsort 默认的升序翻成降序，这样分数最高的框排在最前面。
    order = np.argsort(-scores)

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        # 贪心策略：先取当前最高分框保留下来，再淘汰与它 IoU 超过阈值的剩余框，然后对剩下的框重复这个过程，直到没有框可留。
        rest = order[1:]
        # 两个框的左上角坐标取较大值、右下角坐标取较小值，得到它们交叠的那个小矩形；如果算出的宽或高为负，说明两框不相交。
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])

        # 宽高至少为 0（用 np.maximum(0.0, ...) 兜底），完全不相交时交集面积为 0。
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = ((boxes[rest, 2] - boxes[rest, 0]) *
                  (boxes[rest, 3] - boxes[rest, 1]))
        # 并集面积 = 两个框各自的面积之和 - 交集面积；除以并集得到 IoU，加了防零保护避免分母为零时报错。
        union = area_i + area_r - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)

        # 保留 IoU 不超过门槛的框进入下一轮继续比较；与已保留框重叠度过高的框被过滤掉，不再参与后续筛选。
        order = rest[iou <= iou_threshold]

    # keep 中下标的顺序就是候选框按分数从高到低的保留顺序，分数最高的排第一。
    return keep


def detect(bgr) -> dict:
    """
    检测单张图中的鸟类目标。

    返回结构化结果（一个字典），其中 box 采用 (x, y, w, h) 格式——即左上角坐标加宽高，与 M1 的部位框口径保持一致，方便调用方直接替换。

    检出失败时返回 ok=False 并说明原因，而不是退回"整张图当主体"——后者会让下游拿到一个看似有效实则错位的框，比明确失败更危险。
    """
    if bgr is None:
        return {"ok": False, "reason": "图像为空"}

    # torch 缺失或权重下载失败会在这里或 _load_model 内抛异常；detect 不吞掉异常，而是让它向上传播。M1 的 locate_subject 在 try/except 中调用它，捕获到异常后就能启用启发式兜底方案。
    import torch

    model, model_name = _load_model()
    # 检测操作在按照 PREP_MAX_SIDE 参数等比缩放后的图像上执行，因此返回的坐标值属于这张缩放图的坐标系，而非原始大图。
    img = imio.resize_max_side(bgr, C.PREP_MAX_SIDE)
    h, w = img.shape[:2]

    # torchvision 的目标检测器（一个基于 PyTorch 预训练好的检测模型）要求输入为 RGB 颜色通道顺序、像素值归一化到 0~1 范围的浮点张量，而 OpenCV 读入的图像是 BGR 顺序且像素值为 0~255，所以需要做颜色和数值范围的转换。
    rgb = img[:, :, ::-1].copy()
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    # 推理阶段只需要前向计算得到结果，不需要反向传播来更新参数，因此用 torch.no_grad() 关闭 autograd（自动求导机制），可以减少不必要的内存占用和计算开销。
    with torch.no_grad():
        out = model([tensor])[0]

    # 模型一次只处理一张图片（batch=1），输出的检测结果从 torch 张量（经 .cpu()）转成 numpy 数组后，按照 COCO 数据集的标签编号筛选出类别为 bird（鸟类）的检测框，过滤掉其他无关物体的结果。
    labels = out["labels"].cpu().numpy()
    scores = out["scores"].cpu().numpy()
    boxes_xyxy = out["boxes"].cpu().numpy()

    # 在所有检测框中，只保留同时满足两个条件的：类别标签等于 bird，并且置信度得分不低于 DET_CONF_THRESHOLD 这个阈值门槛，以此排除误检和低把握的框。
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

    # 后处理分两步：先用 NMS（非极大值抑制，一种去除高度重叠重复框的方法）去掉冗余检测，再从剩下的框里选取置信度最高的那个作为鹦鹉主体的定位框。
    keep = nms(boxes, confs, NMS_IOU_THRESHOLD)
    if not keep:
        return {"ok": False, "reason": "NMS 后无剩余框", "model": model_name}

    # nms 函数返回的保留框下标列表已经按置信度从高到低排好序，所以 keep[0] 就是所有保留框中得分最高的那一个，直接取它作为最终主体框。
    best = keep[0]
    x1, y1, x2, y2 = boxes[best]
    # 将坐标从 (x1, y1, x2, y2) 格式转换为 (x, y, w, h) 格式，其中宽高至少保证为 1 像素以避免零尺寸；起点坐标 x/y 通过取 max(0, ...) 确保不会变成负值。
    bw = max(1, int(round(x2 - x1)))
    bh = max(1, int(round(y2 - y1)))
    bx = max(0, int(round(x1)))
    by = max(0, int(round(y1)))

    # 计算主体检测框的面积占缩放后整幅图像面积的比例，这个比例值会提供给后续的二次校验逻辑和统计汇总使用。
    area_ratio = (bw * bh) / float(max(1, w * h))

    # 对置信度做第二重校验：即使检测器给出了很高的分数，但如果检测框几乎覆盖了整张图，说明模型把背景也当成了鸟的区域，这样的框无法用于后续的部位定位，需要降低其可信度。
    conf = float(confs[best])
    if area_ratio > 0.95:
        conf *= 0.2

    # 这里只保证 x/y 坐标非负且宽高至少为 1 像素，x2/y2 并未显式裁剪到图像边界以内；下游 M1 模块的 region_boxes 会把推导出的部位框重新夹回图像范围内。n_before_nms 记录的是 bird 类别中通过置信度门槛后的候选框数量，而不是模型原始输出的全部框数；后者仅在检测失败时通过 n_raw_boxes 字段报告。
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
    """
    在全部真实鹦鹉照片上运行目标检测，统计检出率。

    本模块报告的核心指标是**定位可用率**，而不是 AP（Average Precision，平均精度）。原因有两个：
    一是项目没有对每张图片标注真实的包围框，无法计算 AP；
    二是对下游任务而言真正重要的是「能不能准确框住主体」，可用率直接量化了这一点。
    若后续补上了逐图标注，本模块会同时报告 AP，接口已经预留。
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
        # detect 函数内部可能出现的异常（如缺少 torch 库或模型权重文件）不在 run 里捕获，一旦发生会中断整轮统计流程；只有检测结果为失败（ok=False）的情况才会被记录到 failed_samples 列表中。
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

    # 只要照片列表不为空就返回 ok=True 表示模块整体运行成功；个别图片的检测失败通过 failed_samples 字段和 detection_rate 数值来体现，不影响整体返回值。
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
        # 失败样本列表和逐条检测明细都做了数量截断以防止输出过大，完整的统计结论以 n_detected（检出数）和 detection_rate（检出率）为准。
        "failed_samples": failed[:10],
        "samples": results[:40],
        # 这里使用 format 方法拼接字符串而不是 % 运算符：因为提示文本中包含中文全角括号与百分号字符，它们会和 % 格式化的占位符规则冲突，导致抛出 unsupported format character 错误。
        "note": ("定位可用率是本模块的核心指标。它直接决定下游部位指标是否可信："
                 "框错了，所有部位数值都错。相比之前的启发式（58%），"
                 "本方案检出率为 {:.1f}%。".format(rate * 100)),
    }

    if save_result:
        # 当 save_result 参数为真时，将结果写入 m2_result.json 文件；如果该文件已存在则会被覆盖。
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
