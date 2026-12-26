# -*- coding: utf-8 -*-
"""M5 粪便形态判别。

这个模块是双通道判定的第二路证据。必须先把它的定位与局限说清楚，否则
很容易被误解成「用它诊断鹦鹉得了什么病」，那样就是过度声称。

**它能做什么**：判断一张粪便照片的形态偏离正常鸟类粪便的程度。判据包括
成形度、颜色异常、水样化程度、与背景的对比关系。这类形态学特征在鸟类之间
有真实共性，因此用家禽数据训练的模型可以迁移到鹦鹉粪便上——但只在
「形态是否异常」这一层，不在「是哪一种病」这一层。

**它不能做什么**，这一条比上一条更重要：

1. 不能给出具体病名。家禽数据集的四类标签是鸡的球虫、沙门氏菌、新城疫，
   鹦鹉的粪便异常成因（多尿症、肝病致尿酸变绿、未消化种子、饮食性变色）
   与这些完全不同，硬套病名就是错误归因。
2. 未经本物种验证。项目没有鹦鹉粪便图，因此这个通道从未在鹦鹉数据上
   校准过。它的输出必须标注「家禽域模型，未经鹦鹉验证」。
3. 不能单独作结论。它是证据之一，由 M6 与体态通道合并后才形成判定。

**为什么仍然值得做**：兽医问诊必看粪便，这是真实诊疗流程里的一环；
排除它会让系统脱离实际使用场景。把它做成「形态偏离程度」而不是「诊断」，
既保留了实用价值，又不越过能力边界。

**当数据缺失时**：若 data/raw/D2 下没有家禽粪便图，本模块不伪造结果，
而是明确返回「数据未就位」，并在摘要中给出下载指引。占位实现给假数字，
比让模块失败更危险，因为假数字会流进报告。
"""

from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio, metrics

# 粪便区域的分割参数。粪便通常落在画面中央、与背景（笼底纸、托盘、垫料）
# 有明显色差，因此用与背景中位色的距离做初步分割。
DROPPING_MIN_AREA_RATIO = 0.005   # 小于该面积视为没找到粪便
DROPPING_MAX_AREA_RATIO = 0.95    # 大于该面积视为分割到整张图


def load_dropping_paths() -> tuple:
    """从 manifest 取粪便通道样本，按来源域与标签分组。

    返回 (家禽样本列表, 鹦鹉样本列表)，每个元素是 (路径, 标签)。
    分开返回是为了让调用方能够明确区分「训练用」与「域校准用」，
    绝不能把两者混在一起算指标。
    """
    manifest = common.read_json(C.MANIFEST, default={}) or {}
    poultry, parrot = [], []
    # 按 channel 过滤；domain=parrot 的单独成组只作域校准，其余归入家禽训练组。
    for rec in manifest.get("records", []):
        if rec.get("channel") != C.CHANNEL_DROPPING:
            continue
        p = os.path.join(C.ROOT, rec.get("path", ""))
        if not os.path.exists(p):
            continue
        item = (p, rec.get("label", "healthy"))
        if rec.get("domain") == "parrot":
            parrot.append(item)
        else:
            poultry.append(item)
    return poultry, parrot


def segment_dropping(bgr):
    """分割出粪便区域，返回 (掩码, 置信度, 诊断信息)。

    做法与 M1 的主体定位同源，但参数不同：粪便通常是画面下半部的一团，
    颜色与背景对比强，因此更依赖颜色距离而不是位置。

    置信度的意义与 M1 一致：分割不可靠时不能给结论。粪便图常见的问题是
    背景与粪便颜色接近（白纸上的浅色粪便）、或者画面里根本没有粪便。
    """
    h, w = bgr.shape[:2]
    # Lab 把亮度与色彩分开（a/b 为色彩对立轴），在此空间用欧氏距离近似色差。
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 背景色用四边中位色估计
    border = np.concatenate([
        lab[0:3, :, :].reshape(-1, 3),
        lab[-3:, :, :].reshape(-1, 3),
        lab[:, 0:3, :].reshape(-1, 3),
        lab[:, -3:, :].reshape(-1, 3),
    ], axis=0)
    bg = np.median(border, axis=0)

    # 每个像素到背景中位色的距离；归一化到 0~255 后交给 Otsu 自动取阈值，
    # 避免写死绝对色差。
    dist = np.linalg.norm(lab - bg.reshape(1, 1, 3), axis=2)
    dist_u8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 闭运算填小孔并连接断裂前景，开运算去掉孤立噪点。
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # 只把面积最大的外轮廓当作粪便主体，其余轮廓视为噪点。
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((h, w), np.uint8), 0.0, {"reason": "没有找到前景区域"}

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    # 面积占比用于识别「没找到粪便」与「前景覆盖整图」两种极端。
    area_ratio = area / float(h * w)

    # 其余像素置 0，只保留主轮廓内部作为最终掩码。
    clean = np.zeros((h, w), np.uint8)
    cv2.drawContours(clean, [largest], -1, 255, -1)

    # 置信度从 1.0 起按问题连乘扣减；reason 记录最后触发的诊断信息。
    conf = 1.0
    reason = "正常"
    if area_ratio < DROPPING_MIN_AREA_RATIO:
        conf *= 0.1
        reason = "前景面积过小（%.3f），可能画面里没有粪便" % area_ratio
    elif area_ratio > DROPPING_MAX_AREA_RATIO:
        conf *= 0.15
        reason = "前景覆盖整图，背景与粪便无法区分"
    elif area_ratio > 0.6:
        conf *= 0.5
        reason = "前景占比偏大（%.2f），分割可能过宽" % area_ratio

    # 填充率：粪便通常是一团，填充率较高；分散的碎点说明分割到了背景纹理
    # fill = 轮廓面积 / 外接矩形面积，0~1；bbox 一并写入诊断信息。
    x, y, bw, bh = cv2.boundingRect(largest)
    fill = area / float(max(1, bw * bh))
    if fill < 0.35:
        conf *= 0.6
        reason = "轮廓填充率低（%.2f），可能是分散噪点" % fill

    return clean, max(0.0, min(1.0, conf)), {
        "reason": reason, "area_ratio": float(area_ratio), "fill": float(fill),
        "bbox": [int(x), int(y), int(bw), int(bh)],
    }


def dropping_features(bgr, mask) -> dict:
    """从粪便区域提取可解释的形态特征。

    这些特征不是随便挑的，每一条都对应兽医看粪便时会看的性质：

    - 面积占比：粪便的「量」。太小可能不是粪便，太大可能是水样扩散。
    - 紧致度（周长平方/面积）：边界规则程度。越接近圆形该值越低（圆约 4π）；
      水样或稀便在图像上摊开、边界不规则时，该值反而升高。
    - 亮度与饱和度均值：颜色是否异常。尿酸应为白色，粪便部分应为棕绿。
    - 颜色离散度：是否有分层（正常粪便有白色尿酸与有色粪便两部分）。
    - 与背景对比度：偏低说明可能是浅色稀便，也可能是根本没拍到粪便。

    这些量都直接可测，不依赖模型，因此即使 M5 的分类器还不存在，
    也能先给出数值并用于阈值判定。这也是本模块能在无训练数据时
    仍然提供有价值输出的原因。
    """
    pixels_bgr = bgr[mask > 0]
    if pixels_bgr.size == 0:
        return {}

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    px_hsv = hsv[mask > 0].astype(np.float32)
    px_lab = lab[mask > 0].astype(np.float32)

    h, w = mask.shape[:2]
    area_ratio = float(np.count_nonzero(mask)) / float(h * w)

    # 紧致度 = 周长² / 面积，圆形取最小值 4π，边界越曲折值越大。
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = max(1.0, cv2.contourArea(c))
        peri = cv2.arcLength(c, True)
        compactness = (peri * peri) / area
    else:
        compactness = 0.0

    # 背景亮度，用于计算对比
    bg_mask = (mask == 0)
    # 背景为空（掩码覆盖整图）时 bg_v 记 0.0，此时对比度不再有物理意义。
    bg_v = float(np.median(hsv[:, :, 2][bg_mask])) if np.any(bg_mask) else 0.0

    # 返回的 8 个特征及其量纲：
    #   drop_area_ratio       粪便掩码占整图面积比例，0~1，无量纲；
    #   drop_compactness      周长² / 面积，无量纲，圆形约 4π、越不规则越大；
    #   drop_value_mean       掩码内 HSV V 通道均值，0~255，表示明暗；
    #   drop_saturation_mean  掩码内 HSV S 通道均值，0~255，表示色彩鲜艳度；
    #   drop_lightness_mean   掩码内 Lab L 通道均值，OpenCV uint8 编码下 0~255；
    #   drop_b_std            掩码内 Lab b 通道标准差，uint8 编码，近似颜色离散度；
    #   drop_bg_contrast      前景 V 均值减背景 V 中位数，-255~255，表示与背景的明暗对比；
    #   drop_pixel_count      掩码内像素个数，个。
    return {
        "drop_area_ratio": area_ratio,
        "drop_compactness": float(compactness),
        "drop_value_mean": float(px_hsv[:, 2].mean()),
        "drop_saturation_mean": float(px_hsv[:, 1].mean()),
        "drop_lightness_mean": float(px_lab[:, 0].mean()),
        "drop_b_std": float(px_lab[:, 2].std()),
        "drop_bg_contrast": float(px_hsv[:, 2].mean()) - bg_v,
        "drop_pixel_count": int(px_hsv.shape[0]),
    }


def analyze(path: str) -> dict:
    """分析单张粪便照片。"""
    bgr = imio.imread(path)
    if bgr is None:
        return {"path": imio.to_relative(path, C.ROOT), "ok": False,
                "reason": "读图失败"}

    from modules import m0_preprocess as m0
    # 先统一预处理（缩放、白平衡、CLAHE 增强、去噪），后续质量评估与粪便分割都基于 proc。
    proc, mid = m0.prepare(bgr)
    if proc is None:
        return {"path": imio.to_relative(path, C.ROOT), "ok": False,
                "reason": "预处理失败"}

    quality = m0.image_quality(proc)
    mask, conf, seg_info = segment_dropping(proc)
    feats = dropping_features(proc, mask)

    # 三项同时满足才算可用：分割置信度 >= 0.35、图片质量合格、特征非空。
    # 注意 0.35 是此处硬编码的下限，与 classify_dropping 的三档阈值无关。
    usable = bool(conf >= 0.35) and bool(quality["usable"]) and bool(feats)
    out = {
        "path": imio.to_relative(path, C.ROOT),
        "ok": True,
        "quality": quality,
        "segment": seg_info,
        "segment_confidence": float(conf),
        "features": feats,
        "result_usable": usable,
    }
    if not usable:
        # 失败原因按「质量 → 分割 → 特征」的优先级只给出第一条。
        if not quality["usable"]:
            out["unusable_reason"] = "图像质量不合格：%s" % quality["reason"]
        elif conf < 0.35:
            out["unusable_reason"] = "粪便区域分割不可靠：%s" % seg_info.get("reason", "")
        else:
            out["unusable_reason"] = "未能提取到有效的粪便特征"
    return out


# ---------------------------------------------------------------- 二分类模型
#
# 训练做二分类（健康 vs 异常），输出只给形态偏离程度。这两个决定分开的理由写在 config 的
# M5 段注释里，核心是因为原始四类标签是鸡的疾病，套到鹦鹉身上就是错误归因。
# 训练用全标签是为了在独立测试集上报告健康 / 异常图像分类准确率（V7）；
# 分类器输入是图片而不是那 8 个形态特征，因此不能把这一指标当作形态特征判别力的证明。


def _build_classifier():
    """一个刻意小的卷积分类器。

    为什么不直接用 ResNet18 迁移：D2 是粪便特写，与 ImageNet 的自然图像
    差异很大，迁移收益有限；而且 V2 要求教师机纯 CPU 5 分钟内跑完，
    ResNet18 在 CPU 上前向就要几十毫秒一张。这里用四层卷积的小网络，
    参数约 12 万，CPU 上训练 4000 张 12 轮在 3~4 分钟内。

    结构选择：三次 3×3 卷积 + 池化把 96 降到 12，再全局平均池化。
    全局平均而不是全连接展平，是为了参数量不随输入尺寸爆炸，
    也让模型更关注「有没有某类纹理」而不是「纹理在哪个固定位置」。
    """
    import torch.nn as nn

    class Net(nn.Module):
        """M5 的小型卷积网络：输入 NCHW 图像张量，输出 n_classes 维未归一化 logits。"""
        def __init__(self, n_classes=4):
            """搭建卷积特征提取骨干与线性分类头。"""
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=1, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),                      # 96 → 48

                nn.Conv2d(24, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),                      # 48 → 24

                nn.Conv2d(48, 96, 3, padding=1),
                nn.BatchNorm2d(96),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),                      # 24 → 12

                # 全局平均池化把每个通道压成一个数，使网络接受任意输入尺寸。
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(96, n_classes),
            )

        def forward(self, x):
            """前向传播：x 为 (N, 3, H, W) 的 RGB 浮点张量，返回 (N, n_classes) 的 logits。"""
            return self.head(self.features(x))

    return Net(C.M5_NUM_CLASSES)


def load_classifier_data(records, size: int = None, max_images: int = None):
    """载入二分类训练数据，按类别等比抽样。

    输入 records 是 (路径, 标签) 列表；标签可以是四类原始标签
    （healthy / cocci / salmo / ncd），也可以是已经合并过的二分类标签
    （healthy / abnormal）。这里都接受：原始四类按 C.M5_SOURCE_TO_BINARY
    合并成健康与异常两类，已经是二分类的保持原样。
    合并是真实的类别合并，不是丢弃：三类病征全部进入「异常」，
    只是不再区分具体是哪一种。

    等比抽样而不是直接截断：健康类 2404 张、异常类合计 5663 张，
    若按顺序截断，两类比例会偏离，导致模型偏向多数类。

    返回 (图像数组 NCHW, 标签数组, 实际各类数量)。
    """
    size = C.M5_INPUT_SIZE if size is None else size
    max_images = C.M5_MAX_IMAGES if max_images is None else max_images

    # 先按二分类标签分组。
    #
    # 这里要同时接受两种形态的标签，这一步是修一个隐蔽 bug 时加的：
    #   - 原始四类标签（healthy/cocci/salmo/ncd）——来自 manifest；
    #   - 已合并的二分类标签（healthy/abnormal）——run() 里已映射过一遍。
    # 早先只认前一种，而 run() 传入的已经是后一种，
    # "abnormal" 在 M5_SOURCE_TO_BINARY 里查不到，于是整类被静默丢弃，
    # 验证集只剩健康类 481 张，准确率却显示 100%。
    # 这种「静默丢类 + 指标看起来完美」的组合是最危险的，
    # 因此现在两种都接受，并在下面用断言确保两类都在。
    by_cls = {}
    for path, label in records:
        if label in C.M5_CLASS_NAMES:
            bin_label = label                      # 已是二分类标签
        elif label in C.M5_SOURCE_TO_BINARY:
            bin_label = C.M5_SOURCE_TO_BINARY[label]  # 原始四类标签
        else:
            continue
        by_cls.setdefault(bin_label, []).append(path)

    if not by_cls:
        # 空输入时返回形状正确的空批次，便于上层用 x.shape[0] == 0 判断。
        return np.zeros((0, 3, size, size), np.float32), np.zeros(0, np.int64), {}

    if max_images is None or int(max_images) <= 0:
        # None / 0 表示使用完整训练集，不抽样。
        quota = {name: len(paths) for name, paths in by_cls.items()}
    else:
        total_avail = sum(len(v) for v in by_cls.values())
        quota = {}
        for name, paths in by_cls.items():
            share = int(round(max_images * len(paths) / float(total_avail)))
            # 关键：配额不能小于该类实际可用数量与一个下限的较小者。
            # 早先这里写成 max(share, min(len(paths), 40)) 之后又 min(quota, len(paths))，
            # 当 max_images 很小时（例如验证集被误传 1000），少数类的配额会被算成 0，
            # 该类整类消失，指标随即失真。加 max(1, ...) 保证每一类至少进 1 张，
            # 但更重要的修正在调用方：验证集根本不该抽样。
            share = max(share, min(len(paths), 40), 1)
            quota[name] = min(share, len(paths))

    # 用配置种子初始化局部随机数发生器；每类内部独立打乱，保证重复运行抽样一致。
    rng = np.random.RandomState(C.SEED)
    imgs, labels = [], []
    counts = {}

    # 固定按 C.M5_CLASS_NAMES 的顺序遍历，标签下标就是 name 在该表中的位置。
    for name in C.M5_CLASS_NAMES:
        paths = by_cls.get(name, [])
        if not paths:
            continue
        idx = np.arange(len(paths))
        rng.shuffle(idx)
        picked = [paths[i] for i in idx[:quota[name]]]
        n_ok = 0
        # 读图失败的样本直接跳过，不计入 counts；counts 记录实际成功载入数量。
        for p in picked:
            bgr = imio.imread(p)
            if bgr is None:
                continue
            # 统一缩放到 size×size；OpenCV 读入为 BGR，模型按 RGB 训练，故先反转通道，
            # 再除以 255 归一化，最后 HWC→CHW 对齐 PyTorch 输入格式。
            img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
            rgb = img[:, :, ::-1].astype(np.float32) / 255.0
            imgs.append(np.transpose(rgb, (2, 0, 1)))
            labels.append(C.M5_CLASS_NAMES.index(name))
            n_ok += 1
        counts[name] = n_ok

    if not imgs:
        # 没有任何样本成功载入时返回空数组与真实 counts。
        return (np.zeros((0, 3, size, size), np.float32),
                np.zeros(0, np.int64), counts)
    return (np.stack(imgs, axis=0).astype(np.float32),
            np.asarray(labels, dtype=np.int64), counts)


def train_classifier(train_records, val_records, test_records, verbose: bool = True):
    """训练二分类器并返回 (模型, 训练信息, 测试集评估结果)。

    验证集只用于挑选最佳 epoch 权重；测试集只在训练完成后评估一次，
    不参与选权重或任何超参数调整。
    """
    import torch
    import torch.nn as nn

    # 固定 Python、NumPy 与 PyTorch 的随机种子，保证同一配置下训练可复现。
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    # 有 CUDA 就用 GPU，否则退回 CPU；后续模型与张量都按这个 device 放置。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if verbose:
        if C.M5_MAX_IMAGES is None or int(C.M5_MAX_IMAGES) <= 0:
            con.info("载入完整训练集（不抽样）")
        else:
            con.info("载入二分类训练数据（按类别等比抽样，上限 %d 张）"
                     % C.M5_MAX_IMAGES)

    x_tr, y_tr, cnt_tr = load_classifier_data(train_records)

    # 验证集不做任何抽样，全量载入。这一条是修 bug 时加的，起因是一次严重错误：
    # 早先这里写成 load_classifier_data(val_records, max_images=C.M5_MAX_IMAGES // 4)，
    # 验证集因此又被抽了一次样，结果抽出来的 481 张**全部是健康类，异常类 0 张**，
    # 于是「总体准确率 100%」——模型只要全部猜健康就全对。
    # 这种 100% 比 82% 更危险，因为它看起来完美，实际上什么都没测。
    # 验证集必须保持分层划分时的原始构成，任何二次抽样都可能破坏类别比例。
    x_va, y_va, cnt_va = load_classifier_data(val_records, max_images=10 ** 9)
    # 测试集同样全量载入，且只在训练结束后评估一次。
    x_te, y_te, cnt_te = load_classifier_data(test_records, max_images=10 ** 9)

    # 任一子集为空就直接失败，避免用空数组训练或计算指标。
    if x_tr.shape[0] == 0 or x_va.shape[0] == 0 or x_te.shape[0] == 0:
        return None, {"error": "训练或评估数据为空"}, {}

    # 验证集与测试集都必须两个类都有，否则任何准确率都无意义。
    for split_name, y_arr, cnt in (("验证集", y_va, cnt_va),
                                   ("测试集", y_te, cnt_te)):
        n_cls_present = len(set(int(v) for v in np.unique(y_arr)))
        if n_cls_present < C.M5_NUM_CLASSES:
            key = "counts_%s" % split_name
            return None, {"error": "%s只含 %d 个类别，指标无意义"
                                   % (split_name, n_cls_present),
                          key: cnt}, {}

    if verbose:
        con.ok("训练 %d 张，验证 %d 张，测试 %d 张"
               % (x_tr.shape[0], x_va.shape[0], x_te.shape[0]))
        con.muted("训练集各类数量：%s" % cnt_tr)
        con.muted("验证集各类数量：%s" % cnt_va)
        con.muted("测试集各类数量：%s" % cnt_te)

    model = _build_classifier().to(device)
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va).to(device)
    yv = torch.from_numpy(y_va)

    # 优化器用 Adam、损失用交叉熵；模型输出 logits，CrossEntropyLoss 内部做 softmax。
    optimizer = torch.optim.Adam(model.parameters(), lr=C.M5_LR)
    criterion = nn.CrossEntropyLoss()

    n = xt.shape[0]
    # 批大小不超过样本总数，避免小样本时取到空批次。
    batch = min(C.M5_BATCH, n)
    # history 存每轮平均训练损失；best_state 存验证准确率最高时的权重副本。
    history = []
    best_acc = -1.0
    best_state = None

    t0 = time.time()
    # 每个 epoch 先训练（随机打乱 + 小批反向传播），再在验证集上评估；
    # 损失按批内样本数加权累计，得到该轮的平均损失。
    for ep in range(1, C.M5_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        total, seen = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb = xt[idx].to(device)
            yb = yt[idx].to(device)
            out = model(xb)
            loss = criterion(out, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * idx.shape[0]
            seen += idx.shape[0]
        avg = total / max(1, seen)
        history.append(avg)

        # 每轮只在验证集上看准确率，用于挑选最佳 epoch 权重。
        # 测试集不参与这一步，只在训练结束后评估一次。
        model.eval()
        with torch.no_grad():
            pred = model(xv).argmax(dim=1).cpu()
            acc = float((pred == yv).float().mean().item())
        # 仅在严格提升时替换最佳权重；验证准确率持平时保留更早的 epoch。
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

        if verbose:
            con.muted("轮次 %2d  损失 %.4f  验证准确率 %.4f" % (ep, avg, acc))

    # 恢复验证集上表现最好的权重，而不是最后一轮权重。
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # info 汇总样本规模、类别分布、最佳验证准确率、设备、参数量与耗时，供报告引用。
    info = {
        "n_train": int(x_tr.shape[0]),
        "n_val": int(x_va.shape[0]),
        "n_test": int(x_te.shape[0]),
        "counts_train": cnt_tr,
        "counts_val": cnt_va,
        "counts_test": cnt_te,
        "epochs_run": len(history),
        "final_loss": float(history[-1]) if history else 0.0,
        "best_val_acc": float(best_acc),
        "device": str(device),
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "train_seconds": time.time() - t0,
        "max_images": C.M5_MAX_IMAGES,
    }

    # 最终指标只在独立测试集上计算
    metrics_out = evaluate_classifier(
        model, torch.from_numpy(x_te), torch.from_numpy(y_te), device)
    metrics_out["split"] = "test"
    metrics_out["selection_split"] = "val"
    metrics_out["best_val_accuracy"] = float(best_acc)
    return model, info, metrics_out


def evaluate_classifier(model, x_tensor, y_tensor, device) -> dict:
    """算混淆矩阵、逐类精确率/召回率与总体准确率。"""
    import torch

    n_cls = C.M5_NUM_CLASSES
    # 混淆矩阵 conf[真实标签, 预测标签]，形状为 n_cls × n_cls。
    conf = np.zeros((n_cls, n_cls), np.int64)

    # 只做前向推理：关闭 Dropout/BatchNorm 训练行为，并用 no_grad 不建计算图。
    model.eval()
    with torch.no_grad():
        # 每批 32 张，避免一次性把整个评估集放进显存或内存。
        for i in range(0, x_tensor.shape[0], 32):
            xb = x_tensor[i:i + 32].to(device)
            pred = model(xb).argmax(dim=1).cpu().numpy()
            true = y_tensor[i:i + 32].numpy()
            for t, p in zip(true, pred):
                conf[t, p] += 1

    # 总体准确率 = 混淆矩阵对角线之和 / 总样本数；无样本时记 0.0。
    total = int(conf.sum())
    correct = int(np.trace(conf))
    acc = correct / float(total) if total else 0.0

    per_class = {}
    # 逐类由混淆矩阵推算 tp/fp/fn：行是真实类别，列是预测类别。
    for i, name in enumerate(C.M5_CLASS_NAMES):
        tp = int(conf[i, i])
        fn = int(conf[i, :].sum()) - tp
        fp = int(conf[:, i].sum()) - tp
        prec = tp / float(tp + fp) if (tp + fp) else 0.0
        rec = tp / float(tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[name] = {
            "label": C.M5_CLASS_LABELS.get(name, name),
            "n": int(conf[i, :].sum()),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    # 返回结果同时保留混淆矩阵与逐类指标，便于报告直接引用。
    return {
        "accuracy": acc,
        "n_eval": total,
        "n_correct": correct,
        "confusion": conf.tolist(),
        "per_class": per_class,
    }


def save_classifier(model, path: str = None) -> bool:
    """保存模型权重，返回是否成功。

    path 缺省为 C.M5_WEIGHTS；保存的是 state_dict 而不是整个模型对象，
    因此加载时要先构建同结构的模型再 load_state_dict。
    父目录不存在时会自动创建；任何异常都被捕获并返回 False。
    """
    import torch

    path = path or C.M5_WEIGHTS
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        return True
    except Exception:
        return False


def load_classifier(path: str = None, device=None):
    """加载已训练的二分类器。device=None 时自动选择 CUDA 或 CPU，也可由调用方显式指定；
    权重先读回 CPU 再迁移到目标设备，避免设备不匹配（理由同 M4 的 B11）。"""
    import torch

    path = path or C.M5_WEIGHTS
    if not os.path.exists(path):
        # 权重文件不存在时返回 (None, None)，由调用方决定是否重新训练。
        return None, None
    try:
        model = _build_classifier()
        # 先加载到 CPU 再迁移设备，使训练机与推理机设备不同也能读；
        # weights_only=True 限制只反序列化张量等安全类型，降低加载风险。
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if device is None:
            device = "cuda" if _cuda_available() else "cpu"
        model = model.to(device)
        # 切到推理模式，关闭 Dropout 并使用 BatchNorm 的运行统计量。
        model.eval()
        return model, device
    except Exception:
        # 构建、加载或迁移设备任一步失败都返回 (None, None)，不向上抛异常。
        return None, None


def _cuda_available() -> bool:
    """探测当前环境是否有可用的 CUDA 设备；torch 不可用或探测失败时返回 False。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def classify_dropping(bgr, model=None, device=None) -> dict:
    """对单张粪便图做推理，返回**只含形态偏离程度**的结果。

    这个函数的返回值就是对外契约：它不含任何病名字段。
    二分类概率保留在返回值的 class_probs 里；对外只应读取 shape_deviation
    与 deviation_level。当前调用方是 web/pipeline.py；M6 只读 m5_result.json
    的汇总字段，不直接调用本函数。
    这样即使界面代码写错，也不会把鸡的病名印给用户。
    """
    import torch

    if bgr is None:
        return {"ok": False, "reason": "图像为空"}

    if model is None:
        # 未传入模型时用默认权重路径加载；加载失败则明确返回不可用。
        model, device = load_classifier(device)
    if model is None:
        return {"ok": False, "reason": "M5 权重不可用"}

    if device is None:
        # 调用方未指定设备时，沿用模型参数当前所在设备。
        device = next(model.parameters()).device

    # 预处理必须与训练一致：缩放到 C.M5_INPUT_SIZE、BGR→RGB、除以 255、HWC→CHW。
    size = C.M5_INPUT_SIZE
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))

    # 推理只跑一次前向；unsqueeze(0) 补 batch 维，softmax 把 logits 变成两类概率。
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(chw).unsqueeze(0).to(device)
        probs = torch.softmax(model(xb), dim=1)[0].cpu().numpy()

    p_healthy = float(probs[C.M5_CLASS_NAMES.index("healthy")])
    # 训练是健康/异常二分类，因此 1 - P(healthy) 就是异常类概率，作为形态偏离分。
    deviation = 1.0 - p_healthy

    th = C.M5_DEVIATION_THRESHOLDS
    # 这里比较的是 0~1 的概率偏离分本身，不是 M6 的 ratio（相对阈值倍数）；
    # 阈值取 C.M5_DEVIATION_THRESHOLDS，等于边界时进入更高一档。
    if deviation < th["mild"]:
        level = "未见明显偏离"
    elif deviation < th["strong"]:
        level = "轻度偏离"
    else:
        level = "明显偏离"

    return {
        "ok": True,
        # 对外唯一要用的两个字段
        "shape_deviation": deviation,
        "deviation_level": level,
        # 内部诊断用，不进界面。留在这里是为了报告中能画混淆矩阵、
        # 也为了排查「偏离分为什么高」，但调用方不得向用户展示。
        "class_probs": {n: float(probs[i])
                        for i, n in enumerate(C.M5_CLASS_NAMES)},
        "note": ("形态偏离程度由健康类概率换算，不指向任何具体病名。"
                 "本模型训练数据为家禽粪便，未经鹦鹉验证。"),
    }


def split_three_way(poultry, seed=None):
    """按原始四类分层把家禽样本划分为训练 / 验证 / 测试三份。

    固定种子保证可复现；返回 (train_recs, val_recs, test_recs, split_counts)。
    三个列表中的元素都是 (路径, 二分类标签)，且三份互不重叠。
    """
    # 使用配置种子；调用方可传 seed 覆盖，用于对照或测试。
    rng = np.random.RandomState(C.SEED if seed is None else seed)
    by_src = {}
    # 只接受 M5_SOURCE_TO_BINARY 中的标签；不在表中的（如已合并的 abnormal）会被跳过。
    for path, label in poultry:
        if label not in C.M5_SOURCE_TO_BINARY:
            continue
        by_src.setdefault(label, []).append(path)

    # 按原始类别分别打乱后再切分（分层），保证少数类别也按比例进入三份。
    train_recs, val_recs, test_recs = [], [], []
    split_counts = {}
    for src, paths in by_src.items():
        idx = np.arange(len(paths))
        rng.shuffle(idx)
        n = len(paths)
        # n>=3 时验证集、测试集各至少 1 张；n<3 时不分出验证/测试。
        n_val = max(1, int(round(n * C.M5_VAL_RATIO))) if n >= 3 else 0
        n_test = max(1, int(round(n * C.M5_TEST_RATIO))) if n >= 3 else 0
        # 若分完验证/测试后训练集不足 1 张，则取消验证与测试，全部留作训练。
        if n - n_val - n_test < 1:
            n_val = n_test = 0
        n_train = n - n_val - n_test
        # 输出统一用合并后的二分类标签，分层仍按原始四类进行。
        b = C.M5_SOURCE_TO_BINARY[src]
        for i in idx[:n_train]:
            train_recs.append((paths[i], b))
        for i in idx[n_train:n_train + n_val]:
            val_recs.append((paths[i], b))
        # 测试集取剩余全部样本，数量与下面 split_counts 中的 test 一致。
        for i in idx[n_train + n_val:]:
            test_recs.append((paths[i], b))
        # split_counts 以原始类别为键记录三份数量，供报告展示分层结果。
        split_counts[src] = {"train": n_train, "val": n_val,
                             "test": n - n_train - n_val}
    return train_recs, val_recs, test_recs, split_counts



def run(verbose: bool = True, save_result: bool = True,
        force_retrain: bool = False) -> dict:
    """跑粪便通道。

    数据未就位时不伪造结果。这一点是刻意设计的：若在无数据时返回一个
    看起来合理的数字，那个数字会一路流进 summary.md 和报告，最终变成
    无法追溯来源的假结论。宁可让模块明确报「待数据」，也不要它编。

    数据到位后的流程分两段，两段的产出性质不同：
      1. **形态特征统计**：每条粪便图算 8 个可解释的形态量，
         按标签分组给出均值与标准差。这一段不需要训练，直接可测。
       2. **二分类训练**：用 D2 的四类真实标签合并成健康/异常后训练一个小 CNN，
          报独立测试集上的准确率与混淆矩阵，满足验收项 V7；
          **不是为了给鹦鹉报病名**。

    对外输出只取「形态偏离程度」，二分类概率留在结果 JSON 里供报告与
    排查使用，不进界面。这个分离的理由见 config 的 M5 段注释。
    """
    if verbose:
        con.section("粪便形态判别")

    poultry, parrot = load_dropping_paths()

    if not poultry and not parrot:
        if verbose:
            con.warn("粪便通道数据未就位，本模块暂不产生结果")
            con.muted("需要下载家禽粪便数据集后解压到：")
            con.muted("  data\\raw\\D2\\healthy\\  data\\raw\\D2\\cocci\\", indent=6)
            con.muted("  data\\raw\\D2\\salmo\\    data\\raw\\D2\\ncd\\", indent=6)
            con.muted("下载地址：https://www.kaggle.com/datasets/allandclive/chicken-disease-1", indent=6)
            con.muted("随后重跑 python data/build_dataset.py 即可纳入索引")
        return {
            "module": "m5",
            # ok=True 是刻意设的：数据未就位不是程序错误，而是前置条件未满足。
            # 若在这里返回 False，run.py 会把它计入「失败」，让检查者误以为
            # 代码有 bug。两者的处置方式完全不同，必须在状态上区分开。
            "ok": True,
            "status": "waiting_data",
            "reason": "粪便通道数据未就位，下载家禽粪便数据集后可启用",
            "n_poultry": 0,
            "n_parrot": 0,
        }

    # 固定种子按原始四类分层划分为训练 / 验证 / 测试，保证可复现。
    # 按原始四类分层可以保证 ncd 等少数类别同时出现在三个子集中；
    # 训练与报告仍使用合并后的健康 / 异常二分类标签。
    train_recs, val_recs, test_recs, split_counts = split_three_way(poultry)

    if verbose:
        con.ok("家禽样本 %d 张，划分为训练 %d / 验证 %d / 测试 %d"
               "（按原始四类分层，固定种子）"
               % (len(poultry), len(train_recs), len(val_recs), len(test_recs)))

    # 第一段：形态特征统计。抽样一部分即可，全量 8067 张跑 8 个特征
    # 在 CPU 上要几分钟，而统计量在几百张上已稳定。
    if verbose:
        con.info("提取形态特征（抽样统计各标签分布）")

    feat_sample = []
    seen_label_count = {}
    # seen_label_count 记录每个标签已成功分析的张数（失败样本不计数）。
    for path, label in poultry:
        # 每个标签最多取 200 张做特征统计
        if seen_label_count.get(label, 0) >= 200:
            continue
        r = analyze(path)
        if not r.get("ok") or not r.get("result_usable"):
            continue
        feat_sample.append({"path": r["path"], "label": label,
                            "features": r["features"]})
        seen_label_count[label] = seen_label_count.get(label, 0) + 1

    stats_by_label = {}
    # 按原始四类标签汇总；均值与 np.std 默认的总体标准差（ddof=0），并记录有效样本数。
    for row in feat_sample:
        stats_by_label.setdefault(row["label"], []).append(row["features"])

    feat_summary = {}
    for label, items in stats_by_label.items():
        # 特征键集合来自第一张成功样本；正常流程下所有样本的键相同。
        keys = items[0].keys()
        feat_summary[label] = {
            k: {
                "mean": float(np.mean([it[k] for it in items])),
                "std": float(np.std([it[k] for it in items])),
                "n": len(items),
            }
            for k in keys
        }

    # 第二段：二分类训练或加载
    model = None
    info = {}
    cls_metrics = {}
    weights_saved = None
    # force_retrain 为真时不加载磁盘权重，直接走训练分支。
    if not force_retrain:
        model, dev = load_classifier()
        if model is not None:
            weights_saved = True
            if verbose:
                con.ok("已加载既有二分类权重，跳过训练")

    # load_classifier 失败时返回 None，于是下面自动进入训练分支。
    if model is None:
        if verbose:
            con.info("训练二分类器：%d 张训练、%d 张验证、%d 张测试，上限 %d 轮"
                     % (len(train_recs), len(val_recs), len(test_recs),
                        C.M5_EPOCHS))
            con.muted("这一步是为了在独立测试集上报告图像分类准确率（V7），"
                      "不是为了给鹦鹉报病名", indent=6)
        model, info, cls_metrics = train_classifier(
            train_recs, val_recs, test_recs, verbose)
        if model is not None:
            # 训练成功后写回默认权重路径；保存失败要显式告警并记录。
            weights_saved = bool(save_classifier(model))
            if not weights_saved:
                con.fail("M5 权重保存失败：%s" % C.M5_WEIGHTS)
    else:
        # 加载权重时也要在独立测试集上评估一遍。
        #
        # 这一步是修一个真缺陷时加的：早先加载分支直接跳过评估，
        # cls_metrics 是空字典，于是 summary.md 里 M5 段**根本不含准确率**，
        # 验收项 V7 的核心数字在交付文件里看不到。
        # 评估比训练便宜得多（一次前向），没有理由省这一步。
        if verbose:
            con.info("在独立测试集上评估已加载的权重")
        import torch
        x_te, y_te, cnt_te = load_classifier_data(test_recs, max_images=10 ** 9)
        if x_te.shape[0] > 0:
            cls_metrics = evaluate_classifier(
                model, torch.from_numpy(x_te), torch.from_numpy(y_te), dev)
            cls_metrics["split"] = "test"
            cls_metrics["selection_split"] = "val"
            # 加载分支的 info 只填本分支能获得的字段，loaded_from_disk 标出权重来源。
            info = {
                "n_train": len(train_recs),
                "n_val": len(val_recs),
                "n_test": int(x_te.shape[0]),
                "counts_test": cnt_te,
                "loaded_from_disk": True,
                "param_count": int(sum(p.numel() for p in model.parameters())),
                "device": str(dev),
            }

    failed = model is None
    failure_reason = ""
    if failed:
        failure_reason = "M5 分类器训练失败"
        if isinstance(info, dict) and info.get("error"):
            failure_reason += "：%s" % info["error"]

    # 对外结果结构：
    #   status=ready 表示数据已就位；
    #   split_counts / split_strategy 记录三划分的数量与依据；
    #   feature_stats 是各原始标签的形态特征均值、标准差与样本数；
    #   classification 是二分类测试集指标，仅用于诊断与报告，不进界面；
    #   deviation_thresholds 是 classify_dropping 三档判定所用阈值。
    result = {
        "module": "m5",
        "ok": not failed,
        "status": "failed" if failed else "ready",
        "n_poultry": len(poultry),
        "n_parrot": len(parrot),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
        "n_test": len(test_recs),
        "split_counts": split_counts,
        "split_strategy": ("按原始四类标签分层，固定种子；"
                           "验证集只用于挑选最佳 epoch 权重，测试集只在训练后评估一次"),
        "n_features_analyzed": len(feat_sample),
        "feature_stats": feat_summary,
        # 二分类指标：内部诊断与报告用，不进界面
        "classification": cls_metrics,
        "train_info": info,
        "weights_saved": weights_saved,
        "input_size": C.M5_INPUT_SIZE,
        "max_images": C.M5_MAX_IMAGES,
        "deviation_thresholds": C.M5_DEVIATION_THRESHOLDS,
        "note": ("本通道对外仅输出粪便形态偏离程度，不输出具体病名。"
                 "二分类准确率是在独立测试集上测得的图像分类指标，"
                 "训练数据全部来自家禽，未经鹦鹉粪便验证，"
                 "结论须结合体态通道共同判断。"),
    }
    if failed:
        result["reason"] = failure_reason

    if save_result:
        if not common.write_json(os.path.join(C.OUTPUT_DIR, "m5_result.json"), result):
            con.fail("M5 结果文件写入失败：outputs/m5_result.json")
            result["ok"] = False
            result["status"] = "failed"
            if not result.get("reason"):
                result["reason"] = "m5_result.json 写入失败"

    if verbose:
        con.warn("本通道仅输出形态偏离程度，不输出病名；"
                 "训练数据为家禽域，未经鹦鹉粪便验证")
        if cls_metrics.get("accuracy") is not None:
            con.section("二分类测试结果（内部诊断用，不对外输出病名）")
            con.table(
                ["指标", "数值", "说明"],
                [
                    ["总体准确率", common.pct(cls_metrics["accuracy"]),
                     "%d / %d 张分类正确" % (cls_metrics["n_correct"],
                                             cls_metrics["n_eval"])],
                    ["评估样本数", "%d" % cls_metrics["n_eval"],
                     "独立测试集（按原始四类分层，固定种子）"],
                    ["训练集样本数", "%d" % len(train_recs),
                     ("完整训练集（不抽样）"
                      if C.M5_MAX_IMAGES is None or int(C.M5_MAX_IMAGES) <= 0
                      else "按类别等比抽样，实际训练上限 %d 张" % C.M5_MAX_IMAGES)],
                    ["参数量", common.fmt(info.get("param_count")),
                     "小 CNN，CPU 可训"],
                ],
            )
            per = cls_metrics.get("per_class", {})
            if per:
                con.section("逐类表现")
                con.table(
                    ["类别", "样本数", "精确率", "召回率", "F1"],
                    [[v["label"], "%d" % v["n"],
                      common.pct(v["precision"]), common.pct(v["recall"]),
                      common.fmt(v["f1"], 3)]
                     for v in per.values()],
                    aligns=["left", "right", "right", "right", "right"],
                )
        if feat_summary:
            con.section("各标签下的形态特征均值")
            labels = list(feat_summary.keys())
            keys = list(next(iter(feat_summary.values())).keys())
            tbl_rows = []
            for k in keys:
                tbl_rows.append([k] + [common.fmt(feat_summary[lb][k]["mean"], 3)
                                       for lb in labels])
            con.table(["特征"] + labels, tbl_rows,
                      aligns=["left"] + ["right"] * len(labels))

    return result


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M5 粪便形态判别 · 单独运行")
    run()
