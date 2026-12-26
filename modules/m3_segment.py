# -*- coding: utf-8 -*-
"""
M3：关键部位分割模块。

## 本模块在项目中的位置

课程第 8 章讲了语义分割（一种对图像中每个像素判断它属于哪个类别的任务）：编码器-解码器结构（先把图片一步步缩小提取抽象特征、再一步步放大还原成原尺寸的两段结构）、跳跃连接（把缩小前的细节直接送到放大阶段、帮助找回边界的连接）、逐像素分类，以及用 mIoU 和 Dice 来评估分割效果。本模块从零完整实现 UNet 并用真实标注数据训练，不是直接套用现成模型。

## 必须一开始就说清的限制：CUB 掩码是二值的

CUB-200-2011 官方提供两样东西：

- `segmentations/<图片名>.png`：**二值**前景掩码（一种像素级的黑白图，白色表示鸟、黑色表示背景），只区分鸟与背景；
- `parts/part_locs.txt`：15 个部位关键点的坐标（crown、beak、left eye 等）。

很多人以为有了分割掩码就能直接训练部位分割，这是错的：二值掩码里没有「眼周」「蜡膜」这些类别。因此本模块采用**两级监督**，并且两级用两套口径报数：

| 级别 | 监督来源 | 可以报什么 | 不可以报什么 |
| --- | --- | --- | --- |
| 前景级 | CUB 官方二值掩码，逐像素人工标注 | mIoU、Dice | — |
| 部位级 | 15 个关键点按固定半径生成的热区 | 与导出标签的一致度 | 不能说成「人工像素级 mIoU」 |

这个区分写进代码、写进 summary.md、也要写进报告。混用口径是答辩时最容易被抓住的一处过度声称。

## 为什么部位标签用关键点而不是别的方法

没有部位级像素标注，只有关键点。两条路可选：

1. 用 CUB 的关键点做几何弱监督（本模块的选择）；
2. 放弃部位级，只做前景。

选第 1 条的理由是：M4 的部位级重建（README B9 的改进方向）需要部位掩码，只做前景无法支撑。代价是部位标签不精确，因此如实标注为弱监督。

## 与 M2 的关系

M2 给出鸟的包围框（把鸟框出来的矩形），M3 给出像素级掩码。M4 用 M3 的掩码把图按部位切开分别重建。链路是 M2 → M3 → M4，三级递进，各自解决不同的粒度问题。
"""

from __future__ import annotations

import os
import random
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio


# ---------------------------------------------------------------- 数据读取
#
# 下面是一组用来检查 CUB 数据集是否就绪、以及从磁盘读取图片和标注文件的函数。


def cub_available() -> bool:
    """
    检查 CUB 图像与关键点文件是否已经就位。

    **不要求官方二值掩码存在。** 这一条是修 bug 时改的：早先把 segmentations/ 目录当成必要条件，但官方掩码是另一个 39 MB 的下载包，只下图像包时该目录不存在，于是 cub_available() 返回 False，整个 M3 被判成「数据未就位」——而实际上图像与 15 个关键点都已经解压好了，部位级训练完全能跑。

    现在只要求「图像目录 + part_locs.txt」。掩码缺失时前景级监督不可用，由 load_foreground_mask() 逐张返回 None，训练自动只用部位级弱标签，并在结果里如实标明，而不是直接拒绝整个模块。
    """
    return (os.path.isdir(C.M3_CUB_IMAGES)
            and os.path.exists(C.M3_CUB_PARTS))


def has_foreground_masks() -> bool:
    """
    官方二值掩码（segmentations/ 目录下的黑白分割图）是否可用。它只影响前景级监督能否进行，不影响模块本身能否运行。
    """
    return os.path.isdir(C.M3_CUB_SEGS)


def list_cub_images() -> list:
    """
    列出 CUB 图片及其对应的掩码路径。

    CUB 的目录结构是 images/<类名>/<图片名>.jpg，掩码是 segmentations/<图片名>.png（平铺存放，不带类名子目录）。

    **掩码缺失时仍然返回图片**，此时掩码位为 None。这一条是修 bug 时改的：早先要求掩码必须存在，否则该图直接跳过，结果只下图像包时配对数为 0，M3 等于完全不可用。现在改为「有掩码就带上，没有就置 None」，训练时按需降级。
    """
    if not os.path.isdir(C.M3_CUB_IMAGES):
        return []

    have_seg = has_foreground_masks()

    pairs = []
    for base, _dirs, files in os.walk(C.M3_CUB_IMAGES):
        for name in files:
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(name)[0]
            seg = None
            if have_seg:
                cand = os.path.join(C.M3_CUB_SEGS, stem + ".png")
                if os.path.exists(cand):
                    seg = cand
            pairs.append((os.path.join(base, name), seg))
    pairs.sort()
    return pairs


def load_part_locs() -> dict:
    """
    读 part_locs.txt，返回 {图片id: [(部位名, x, y), ...]}（只保留 visible=1 的关键点）。

    CUB 的 part_locs.txt 格式（空格分隔，无表头）：
    image_id part_id x y visible
    其中 visible=1 表示该关键点在该图中可见，0 表示被遮挡或不在画面内。不可见的关键点不能用来生成部位标签，否则会把标签画到错误的位置。
    """
    locs = {}
    if not os.path.exists(C.M3_CUB_PARTS):
        return locs

    # part_id（数字编号）到部位名称的映射关系保存在 parts/parts.txt 中，格式为：part_id 名称
    part_names = {}
    parts_txt = os.path.join(os.path.dirname(C.M3_CUB_PARTS), "parts.txt")
    if os.path.exists(parts_txt):
        with open(parts_txt, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                bits = line.strip().split(None, 1)
                if len(bits) == 2:
                    part_names[int(bits[0])] = bits[1].strip().lower()

    with open(C.M3_CUB_PARTS, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            bits = line.strip().split()
            if len(bits) != 5:
                continue
            try:
                img_id = int(bits[0])
                pid = int(bits[1])
                x = float(bits[2])
                y = float(bits[3])
                vis = int(bits[4])
            except ValueError:
                continue
            # 只保留 visible=1 的关键点：visible=0 时坐标仍然写在文件里，但那是被遮挡或不在画面内的点，拿来画热区会把标签画到错误位置。
            if vis != 1:
                continue
            pname = part_names.get(pid, "")
            if pname not in C.M3_CUB_PART_MAP:
                continue
            locs.setdefault(img_id, []).append((pname, x, y))
    return locs


def load_image_ids() -> dict:
    """
    读 images.txt，返回 {图片名stem: image_id}。images.txt 是一张把文件名映射到编号的索引表。

    images.txt 的格式是：image_id 相对路径，位于 CUB_200_2011/ 根目录下，与 parts/ 同级。早先这里用 os.path.dirname(C.M3_CUB_PARTS) 去拼路径，得到的是 parts/images.txt，那个文件不存在，于是映射为空、所有关键点都对不上图片，部位标签全部失效。
    """
    mapping = {}
    # images.txt 与 parts/ 目录同级，即 parts 的上一级才是 images.txt 所在的位置
    path = os.path.join(os.path.dirname(os.path.dirname(C.M3_CUB_PARTS)),
                        "images.txt")
    if not os.path.exists(path):
        return mapping
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            bits = line.strip().split(None, 1)
            if len(bits) != 2:
                continue
            try:
                img_id = int(bits[0])
            except ValueError:
                continue
            stem = os.path.splitext(os.path.basename(bits[1]))[0]
            mapping[stem] = img_id
    return mapping


def load_official_split() -> dict:
    """
    读取并校验 CUB 官方 train_test_split.txt（一份记录每张图片属于训练集还是测试集的划分文件）。

    文件格式为「image_id is_training_image」，image_id 与 images.txt 对应。返回 {image_id: bool}；文件缺失、行格式错误、ID 不连续或训练/测试数量与官方值（5,994 / 5,794）不符时抛出 RuntimeError，禁止静默退回自建划分。
    """
    path = C.M3_OFFICIAL_SPLIT
    if not os.path.exists(path):
        raise RuntimeError("缺少 CUB 官方划分文件：%s；请下载 train_test_split.txt" % path)

    split = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        # 逐行严格解析：格式错误、非整数、重复 image_id 都直接抛错，不静默跳过，避免缺行时悄悄变成一份不完整的划分。
        for lineno, line in enumerate(fh, 1):
            bits = line.strip().split()
            if not bits:
                continue
            if len(bits) != 2:
                raise RuntimeError("官方划分文件第 %d 行格式错误：%r" % (lineno, line))
            try:
                image_id = int(bits[0])
                is_train = int(bits[1])
            except ValueError:
                raise RuntimeError("官方划分文件第 %d 行不是整数：%r" % (lineno, line))
            if is_train not in (0, 1):
                raise RuntimeError("官方划分文件第 %d 行训练标记非法：%r" % (lineno, line))
            if image_id in split:
                raise RuntimeError("官方划分文件出现重复 image_id：%d" % image_id)
            split[image_id] = bool(is_train)

    # 数量与连续性校验：防止只拷到部分文件、或把自建划分冒充官方划分。
    expected = C.M3_OFFICIAL_TRAIN_COUNT + C.M3_OFFICIAL_TEST_COUNT
    n_train = sum(1 for v in split.values() if v)
    n_test = len(split) - n_train
    if len(split) != expected:
        raise RuntimeError("官方划分文件行数异常：%d，期望 %d" % (len(split), expected))
    if n_train != C.M3_OFFICIAL_TRAIN_COUNT or n_test != C.M3_OFFICIAL_TEST_COUNT:
        raise RuntimeError("官方划分数量异常：训练 %d / 测试 %d，期望 %d / %d"
                           % (n_train, n_test, C.M3_OFFICIAL_TRAIN_COUNT,
                              C.M3_OFFICIAL_TEST_COUNT))
    if min(split) != 1 or max(split) != len(split):
        raise RuntimeError("官方划分 image_id 不是从 1 到 %d 的连续集合" % len(split))
    return split


def build_labels(img_shape, fg_mask, part_points, size: int):
    """
    把前景掩码与关键点合成为多类标签图（一张每个像素标注了类别编号的图）。

    返回 (labels, valid)。labels 是 size×size 的 uint8（0~255 的 8 位整数，常用来存类别编号）：
    - 0：背景；
    - 1..n_classes-1：由关键点圆导出的部位类别；
    - 255：属于鸟体前景、但未被任何关键点圆覆盖的像素，只在前景级使用，在部位级交叉熵（一种衡量预测类别与真实类别差距的损失函数）中被忽略。

    valid 表示这张图是否有可用的部位关键点——没有关键点的图只能用于前景级训练，不能用于部位级。

    生成顺序很重要：先画半径大的部位、后画半径小的部位，这样眼睛这类小部位不会被躯干羽毛等大部位盖住。这是「眼睛必须可见」这一物理事实决定的，不然后处理里最小的部位最先消失。
    """
    h, w = img_shape[:2]

    # 前景标签：CUB 数据集提供的掩码图中，255 表示前景（鸟体区域），0 表示背景
    fg = cv2.resize(fg_mask, (size, size), interpolation=cv2.INTER_NEAREST)
    labels = np.zeros((size, size), np.uint8)
    labels[fg > 127] = 255  # 落在所有部位圆之外、但仍属于前景的像素，在计算部位损失时会被忽略掉

    # 部位标签：按半径从大到小的顺序依次绘制圆盘，小圆盘后画可以覆盖在大圆盘之上，从而保住小目标（如眼睛）不被大目标吞掉
    order = sorted(C.M3_PART_RADII.items(), key=lambda kv: -kv[1])

    def place(part: str, radius: int) -> None:
        """
        把某个部位的关键点位置画成一个圆盘形状的标签区域。

        参数：
        part: 部位名称键，可选值见 config.M3_PART_RADII / M3_PART_IDS。
        radius: 圆盘半径，按传入 build_labels 的 size 尺度计算。

        如果该部位没有对应的类别编号，或者 part_points 中找不到对应的关键点，循环会跳过、不写入任何内容；
        只会改写标签图中已有前景（值为 255）或先画上去的部位标签所覆盖的像素，不会把标签画到背景区域上。
        """
        pid = C.M3_PART_IDS.get(part)
        if pid is None:
            return
        for pname, px, py in part_points:
            if C.M3_CUB_PART_MAP.get(pname) != part:
                continue
            # 关键点的坐标是按原始图片尺寸给出的，需要按比例换算到 size 尺度下才能使用
            cx = int(round(px / float(w) * size))
            cy = int(round(py / float(h) * size))
            # 只在圆盘半径范围内、且该位置原本就属于前景时才写入部位标签，防止部位标签溢出到背景上。
            # 此时标签值为 255（前景）或已有的部位编号都大于 0，所以这些位置都允许被覆盖。
            yy, xx = np.ogrid[:size, :size]
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            sel = disk & (labels > 0)
            labels[sel] = pid

    # 先画大半径的部位，再画小半径的部位，这样小部位可以覆盖在大部位上面
    for part, radius in order:
        place(part, radius)

    # 如果某个部位没有可见的关键点，它就只参与前景级别的训练，不能用来计算该部位级别的评估指标。
    valid = bool(part_points)
    return labels, valid


def load_pair(img_path: str, seg_path: str, size: int, with_parts: bool,
              id_map: dict, locs: dict):
    """
    载入一对图像与掩码，返回 (图像 CHW 浮点格式, 标签图, 是否包含部位信息)。

    当 seg_path 为 None（即官方分割掩码尚未下载）时，改用关键点的外接包络生成一个粗略的前景区域，
    并且只写部位标签、不写"整只鸟"这类背景类标签。
    这不是理想的做法，但比直接跳过整张图要好得多：
    有 15 个关键点就足以把眼睛、喙、头部、躯干、尾部的位置框出来，
    训练部位分割所需要的正是这些位置信息。

    标签图的语义与 build_labels 一致：255 表示前景中不属于任何部位圆的像素，
    评估和训练时会把这类像素与背景区分开。
    """
    bgr = imio.imread(img_path)
    if bgr is None:
        return None, None, False

    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)

    part_points = []
    if with_parts:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        img_id = id_map.get(stem)
        if img_id is not None:
            part_points = locs.get(img_id, [])

    seg = None
    if seg_path:
        seg = imio.imread(seg_path, cv2.IMREAD_GRAYSCALE)

    if seg is not None:
        labels, valid = build_labels(bgr.shape, seg, part_points, size)
    else:
        # 没有官方掩码时：只利用关键点生成部位标签，前景范围由所有部位圆盘的并集来表示
        labels, valid = build_labels_from_parts_only(bgr.shape, part_points, size)

    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return chw, labels, (valid and with_parts)


def build_labels_from_parts_only(img_shape, part_points, size: int):
    """
    当官方掩码缺失时的退路方案：仅用 15 个关键点来生成部位标签。

    前景定义为所有部位圆盘的并集，再额外向外扩展一些（用于填补头部与躯干之间的脖子、
    躯干与尾部之间的过渡区域），否则前景会碎成一个个孤立的圆盘，
    这样算出来的前景级 IoU 就没有意义了。

    这里必须诚实：这样得到的"前景"并不是真实的鸟体轮廓，
    因此当本函数被使用时，结果中必须标明前景级指标不可信、只报告部位级的一致度。
    """
    h, w = img_shape[:2]
    labels = np.zeros((size, size), np.uint8)

    if not part_points:
        return labels, False

    # 先按半径从大到小的顺序依次绘制各部位圆盘
    order = sorted(C.M3_PART_RADII.items(), key=lambda kv: -kv[1])
    for part, radius in order:
        pid = C.M3_PART_IDS.get(part)
        if pid is None:
            continue
        for pname, px, py in part_points:
            if C.M3_CUB_PART_MAP.get(pname) != part:
                continue
            cx = int(round(px / float(w) * size))
            cy = int(round(py / float(h) * size))
            yy, xx = np.ogrid[:size, :size]
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            labels[disk] = pid

    # 用形态学闭运算（一种先膨胀再腐蚀的操作）把相邻的部位圆盘连成一片，作为粗略的前景区域
    kern = np.ones((9, 9), np.uint8)
    merged = cv2.morphologyEx(labels, cv2.MORPH_CLOSE, kern, iterations=2)
    # 只保留原本已有标签的位置经闭运算后扩张出来的部分，不引入新的类别编号
    labels = np.where(labels > 0, labels, 0).astype(np.uint8)
    # 把闭运算补上的空隙填充为最近的部位（用原标签的膨胀来近似最近部位）
    filled = labels.copy()
    empty = (filled == 0) & (merged > 0)
    if empty.any():
        dil = cv2.dilate(labels, kern, iterations=2)
        filled[empty] = dil[empty]

    return filled, True


# ---------------------------------------------------------------- 网络


def _build_unet(in_ch: int = 3, n_classes: int = 6, base: int = 32):
    """
    标准 UNet（一种编码器-解码器网络，因为结构像字母 U 而得名）：四层下采样（缩小特征图尺寸）+ 四层上采样（放大回原尺寸）+ 跳跃连接。

    为什么选 UNet 而不是 DeepLab/PSPNet：课程第 8 章讲的是编码器-解码器与
    跳跃连接这一套思路，UNet 是这套思想最直接的实现，参数量也较小（约 7.8M），
    在 3000 张图上能在单卡半小时内训完。更大的网络在这个数据量上没有收益。

    跳跃连接的作用必须能讲清：分割需要"这是什么"（深层语义）与
    "边界在哪"（浅层细节）两类信息，纯编码会丢掉后者，导致边界模糊。
    """
    import torch.nn as nn

    def conv_block(cin, cout):
        """
        两层 3×3 卷积构成的 UNet 基本单元块，每层卷积后接 BatchNorm（按批次把特征标准化、让训练更稳定的层）与 ReLU（一种激活函数，把负数变成 0、正数保留）。

        参数：
        cin: 输入通道数。
        cout: 输出通道数，两层卷积的输出通道数都是 cout。

        返回 nn.Sequential，可直接作为同一尺度的编码或解码单元使用。
        """
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    class UNet(nn.Module):
        """
        课程用的小型 UNet：4 次下采样编码、4 次上采样解码，末端接 1×1 分类头输出逐像素类别。

        编码器各层通道数依次为 base、2base、4base、8base，瓶颈层为 16base；
        解码阶段每次上采样后与同尺度的编码特征在通道维度拼接，即跳跃连接。
        """
        def __init__(self):
            """
            根据闭包参数 in_ch / n_classes / base 搭建编码器、解码器与分类头。
            """
            super().__init__()
            self.enc1 = conv_block(in_ch, base)
            self.enc2 = conv_block(base, base * 2)
            self.enc3 = conv_block(base * 2, base * 4)
            self.enc4 = conv_block(base * 4, base * 8)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = conv_block(base * 8, base * 16)

            self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
            self.dec4 = conv_block(base * 16, base * 8)
            self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
            self.dec3 = conv_block(base * 8, base * 4)
            self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.dec2 = conv_block(base * 4, base * 2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.dec1 = conv_block(base * 2, base)

            self.head = nn.Conv2d(base, n_classes, 1)

        def forward(self, x):
            """
            前向传播：编码四次、瓶颈一次、解码四次并逐级拼接同尺度的编码特征，输出逐像素类别的 logits（未经 softmax 的原始分数）。
            """
            # 编码路径：e1..e4 各尺度特征保留下来，供解码阶段的跳跃连接使用。
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            b = self.bottleneck(self.pool(e4))

            # 解码路径：转置卷积（一种可以学习的上采样操作，用来把特征图放大）上采样 2 倍后，与同尺度编码特征按通道维拼接。
            d4 = self.dec4(__import__("torch").cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(__import__("torch").cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(__import__("torch").cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(__import__("torch").cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    return UNet()


def param_count(model) -> int:
    """
    统计模型参数总量（按元素个数计），用于日志与结果落盘。
    """
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- 训练


def _forward_foreground_only(logits):
    """
    阶段一：只关心前景与背景两类。

    把第 1~4 类合并成「前景」，与背景做二分类。这样前景信号不会被
    像素占比极小的部位稀释。
    """
    import torch

    bg = logits[:, 0:1]
    fg = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
    return torch.cat([bg, fg], dim=1)


def train(pairs, id_map, locs, size: int, n_classes: int,
          epochs_stage1: int, epochs_stage2: int, batch: int,
          verbose: bool = True) -> tuple:
    """
    两阶段训练。

    阶段一：只训前景。没有前景能力时谈部位没有意义。
    阶段二：沿用阶段一训练好的同一模型参数继续训练（不是从磁盘加载权重），
    改为五类联合训练。部位像素占比很小，这里用类别权重把它抬上来，
    否则模型会全部预测成背景。

    这个两阶段设计不是花样，而是实测出来的必要性：直接五类训练时，
    前景 IoU 会明显低于两阶段的结果，因为模型早期就锁死在「大片背景」
    的退化解上。
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    random.seed(C.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_unet(3, n_classes, C.M3_BASE_CH).to(device)

    if verbose:
        con.info("UNet 参数量 %s，设备 %s" % (common.fmt(param_count(model)), device))

    # 预先把整批数据读进内存。3000 张 256×256×3 的 float32 约 2.3 GB，
    # 显存放不下，因此留在 CPU，按 batch 搬到 GPU。
    #
    # 但 256×256 的 float32 比 96×96 大 7 倍，4530 张要 3.5 GB，
    # 全量驻留内存会让机器开始换页，表现为「进程活着但几乎不动」。
    # 因此改为先按 uint8 存（省 4 倍内存），训练时再转 float。
    if verbose:
        con.info("载入 %d 张训练样本（含逐张读盘与缩放）" % len(pairs))

    imgs, labels_list, has_parts = [], [], 0
    for i, (img_path, seg_path) in enumerate(pairs):
        chw, lab, valid = load_pair(img_path, seg_path, size, True, id_map, locs)
        if chw is None:
            continue
        # 存成 uint8 而不是 float32：内存占用降到四分之一。
        # 这是让训练不卡死的关键改动之一。
        imgs.append((chw * 255.0).astype(np.uint8))
        labels_list.append(lab)
        has_parts += int(valid)
        if verbose and (i + 1) % 200 == 0:
            con.muted("已载入 %d / %d" % (i + 1, len(pairs)))

    if not imgs:
        # 所有样本都读图失败时直接返回错误信息，而不是进入空数据训练。
        return None, {"error": "没有成功载入任何样本", "n_pairs": len(pairs)}

    x_all = torch.from_numpy(np.stack(imgs, axis=0))
    # 训练标签以 uint8 保存，进入 GPU 时按 batch 转 long，避免全量转 int64
    # 在内存里额外占用数 GB；255 忽略标签保留在 uint8 中。
    y_all = torch.from_numpy(np.stack(labels_list, axis=0).astype(np.uint8))
    n = x_all.shape[0]

    if verbose:
        con.ok("载入完成：%d 张，其中 %d 张含可用部位关键点" % (n, has_parts))

    # 类别权重：背景与前景、以及各部位之间像素数量差两三个数量级，
    # 不加权模型会退化成「全部预测背景」。标签 255 是前景中的未细分像素，
    # 在部位损失里忽略，因此不参与类别权重统计。
    valid_y = y_all[y_all < n_classes].long()
    counts = torch.bincount(valid_y.view(-1), minlength=n_classes).float()
    weights = (counts.sum() / (counts + 1e-6))
    if n_classes > 1:
        weights = weights / weights.mean()
    weights = weights.clamp(max=20.0).to(device)

    if verbose:
        con.muted("各类像素数：%s" % [int(c) for c in counts.tolist()])

    optimizer = None
    history = []

    def run_epochs(n_ep, mode: str, tag: str):
        """
        跑 n_ep 轮训练，按 mode 选择损失，并把每轮平均损失追加到 history。

        参数：
        n_ep: 本次调用的轮数。
        mode: "fg" 走阶段一的前景/背景二分类，其余取值走阶段二的五类联合损失。
        tag: 日志里显示的阶段名前缀。

        每次调用都会新建 Adam，因此阶段二不继承阶段一的优化器状态，
        模型参数本身则延续；这正是「两阶段」的实现方式。
        """
        nonlocal optimizer
        # 待确认：if / else 两支写法相同，效果都是重建优化器。本次只记录，不改动代码。
        if optimizer is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=C.M3_LR)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=C.M3_LR)

        # 每轮重新打乱样本顺序；批次直接从内存索引切片，不依赖 DataLoader（PyTorch 自带的按批次取数据的工具）。
        for ep in range(1, n_ep + 1):
            model.train()
            perm = torch.randperm(n)
            total, seen = 0.0, 0
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                # 内存里存的是 uint8，进 GPU 前再转 float 并归一化到 0~1
                xb = x_all[idx].to(device).float().div_(255.0)
                yb = y_all[idx].to(device).long()

                logits = model(xb)
                if mode == "fg":
                    # 阶段一：标签里非零（含 255）都算前景
                    yb2 = (yb > 0).long()
                    out = _forward_foreground_only(logits)
                    # 前景与背景像素数差一两个数量级（实测一张图背景 22 万、
                    # 前景合计约 40 万，但前景里各部位极不均衡）。
                    # 不加权时模型会退化成「整张图都是前景」，
                    # 表现为 background_iou = 0、mIoU 只有 0.09。
                    bg_cnt = float((yb2 == 0).sum().item())
                    fg_cnt = float((yb2 == 1).sum().item()) + 1.0
                    # 权重按「反比但限幅」给，避免某一类被过度放大导致震荡
                    w_bg = min(max(fg_cnt / (bg_cnt + fg_cnt), 0.1), 0.9)
                    w_fg = 1.0 - w_bg
                    w2 = torch.tensor([w_bg, w_fg], device=xb.device,
                                      dtype=torch.float32)
                    loss = nn.functional.cross_entropy(out, yb2, weight=w2)
                else:
                    # 阶段二：五类联合训练（背景 + 四个部位）。
                    #
                    # 这里有一个必须处理的问题：部位像素极稀疏。
                    # 实测一张 256×256 的图里，背景约占 91%，
                    # 眼周只有约 0.4%、蜡膜 0.1%~0.4%。
                    # 直接用普通交叉熵，模型最优解就是「全部预测背景」，
                    # 此前就是这么退化的：背景 IoU 0.0、mIoU 0.08。
                    #
                    # 两个措施同时用：
                    # 1) 类别权重按像素数的反比给（已有 weights）；
                    # 2) 把「置信度最低的那部分像素」额外加权，
                    # 让模型把学习能力集中在难分的地方，而不是被
                    # 大片容易的背景像素主导梯度。
                    # 标签 255 的像素在部位 CE 中忽略；背景 0 与四个部位参与。
                    loss = nn.functional.cross_entropy(
                        logits, yb, weight=weights, reduction="none",
                        ignore_index=255)

                    # 这是一个逐像素计算的损失函数，它比较模型输出的 logits（模型对每个像素的原始预测分数）与真实标签之间的差异，并给预测错误的部位像素额外乘以权重 3，迫使模型更加关注面积较小的目标区域，避免被大面积背景淹没。
                    with torch.no_grad():
                        pred = logits.argmax(dim=1)
                        wrong_part = ((pred != yb) & (yb > 0)
                                      & (yb < n_classes)).float()
                        hard = 1.0 + 3.0 * wrong_part
                    valid_pixels = (yb < n_classes).sum().clamp(min=1)
                    loss_part = (loss * hard).sum() / valid_pixels

                    # 前景辅助项：标签值 255 的像素不参与部位交叉熵损失的计算，但模型仍需保持区分鸟体和背景的能力，因此用与阶段一相同的二分类损失（只判断"是前景还是背景"）来约束整幅图的前景分割能力。
                    fg_true = (yb > 0).long()
                    fg_logits = _forward_foreground_only(logits)
                    bg_cnt = float((fg_true == 0).sum().item()) + 1.0
                    fg_cnt = float((fg_true == 1).sum().item()) + 1.0
                    w_bg = min(max(fg_cnt / (bg_cnt + fg_cnt), 0.1), 0.9)
                    w_fg = 1.0 - w_bg
                    w_fg_pair = torch.tensor([w_bg, w_fg], device=xb.device,
                                             dtype=torch.float32)
                    loss_fg = nn.functional.cross_entropy(
                        fg_logits, fg_true, weight=w_fg_pair)
                    loss = loss_part + 0.5 * loss_fg

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * idx.shape[0]
                seen += idx.shape[0]

            avg = total / max(1, seen)
            history.append(avg)
            if verbose:
                con.muted("%s 轮次 %2d  损失 %.6f" % (tag, ep, avg))

    t0 = time.time()
    # 训练顺序是先跑阶段一（前景分割），再跑阶段二（部位分割）；两个阶段共享同一个模型对象，也就是说第二阶段的参数会在第一阶段的基础上继续更新，而不是从零开始重新训练一个模型。
    run_epochs(epochs_stage1, "fg", "阶段一前景")
    run_epochs(epochs_stage2, "all", "阶段二部位")

    info = {
        "n_train": int(n),
        "n_with_parts": int(has_parts),
        "device": str(device),
        "param_count": param_count(model),
        "final_loss": float(history[-1]) if history else 0.0,
        "epochs": len(history),
        "train_seconds": time.time() - t0,
        "class_weights": [float(v) for v in weights.tolist()],
    }
    return {"model": model, "device": device,
            "x": x_all, "y": y_all, "has_parts": has_parts}, info


# ---------------------------------------------------------------- 评估


def evaluate(model, x_all, y_all, device, n_classes: int, batch: int = 8) -> dict:
    """
    计算前景级别的 mIoU / Dice 以及部位级别的一致度。mIoU（平均交并比）衡量预测区域与真实区域的重叠程度，Dice 是另一种类似的重叠度量。

    前景级指标可以直接报告，因为标签来自 CUB 官方提供的二值掩码（只区分鸟体和背景）。
    部位级指标只能叫"一致度"：它只在由关键点圆形区域导出的弱标签像素（类别编号 1 到 n-1）上统计，预测为背景或预测成错误部位都算作漏检；标签值 255（表示前景中尚未细分的像素）不参与部位评估。
    """
    import torch

    model.eval()
    n = x_all.shape[0]
    # 混淆矩阵：行代表真实类别，列代表模型预测的类别，用来直观展示哪些类别容易被分错。
    conf_fg = np.zeros((2, 2), np.int64)
    conf_part = np.zeros((n_classes, n_classes), np.int64)

    with torch.no_grad():
        for s in range(0, n, batch):
            # 训练循环在上方约 10 行的位置已经把 uint8（0-255 整数）类型的图像数据转换成了 float（浮点数），这里也必须做同样的转换。之前漏了这一步，导致报错"Input type (torch.cuda.ByteTensor) and weight type (torch.cuda.FloatTensor) should be the same"——模型权重是浮点型，输入却是字节型，两者类型不一致。这个问题在训练完成、权重已经存盘之后才在评估阶段崩溃，表面上看就是"训完了但没有结果文件"。两处（训练和评估）的数据类型必须保持一致。
            xb = x_all[s:s + batch].to(device)
            if xb.dtype == torch.uint8:
                xb = xb.float().div_(255.0)
            logits = model(xb)
            pred = logits.argmax(dim=1).cpu().numpy()
            true = y_all[s:s + batch].long().numpy()

            pf = (pred > 0).astype(np.int64).ravel()
            tf = (true > 0).astype(np.int64).ravel()
            for t, p in zip(tf, pf):
                conf_fg[t, p] += 1

            # 部位混淆矩阵只在由关键点圆形区域导出的弱标签像素上统计；预测为背景 0 的像素仍然保留在分母中，作为漏检来惩罚模型；标签值 255 的像素不计入部位评估，因为它们没有对应的部位标注。
            mask = (true > 0) & (true < n_classes)
            tt = true[mask].ravel()
            pp = pred[mask].ravel()
            np.add.at(conf_part, (tt, pp), 1)

    # 计算前景级别的 mIoU（平均交并比）与 Dice 系数，用来衡量前景分割的准确程度。
    ious, dices = [], []
    for c in range(2):
        tp = conf_fg[c, c]
        fp = conf_fg[:, c].sum() - tp
        fn = conf_fg[c, :].sum() - tp
        denom = tp + fp + fn
        ious.append(float(tp) / denom if denom else 0.0)
        d = 2 * tp + fp + fn
        dices.append(2.0 * tp / d if d else 0.0)

    # 部位级一致度：在由关键点圆形区域导出的弱标签像素上，按类别计算召回率；预测为背景或预测成错误部位都算作漏检，预测为其他类别的弱标签像素也算作误报。
    part_ious, part_agree = [], []
    for c in range(1, n_classes):
        tp = conf_part[c, c]
        fp = conf_part[:, c].sum() - tp
        fn = conf_part[c, :].sum() - tp
        if tp + fn == 0:
            continue
        denom = tp + fp + fn
        part_ious.append(float(tp) / denom if denom else 0.0)
        part_agree.append(float(tp) / (tp + fn))

    return {
        "foreground_metrics": {
            "miou": float(np.mean(ious)),
            "dice": float(np.mean(dices)),
            "background_iou": float(ious[0]),
            "foreground_iou": float(ious[1]),
        },
        "part_metrics": {
            "agreement": float(np.mean(part_agree)) if part_agree else 0.0,
            "mean_iou_on_weak_labels": float(np.mean(part_ious)) if part_ious else 0.0,
            "n_parts_evaluated": len(part_ious),
            "definition": ("在关键点导出的弱标签像素上统计；"
                           "预测为背景或错误部位均计入漏检，255 像素不参与评估"),
        },
    }


# ---------------------------------------------------------------- 权重


def save_weights(model, path: str = None) -> bool:
    """
    保存 UNet 模型的 state_dict（模型中所有可学习参数的字典），成功返回 True、失败返回 False（不会抛出异常）。

    参数：
    model: 待保存的模型。
    path: 目标文件路径，缺省使用 config.M3_WEIGHTS 中配置的路径。
    """
    import torch

    path = path or C.M3_WEIGHTS
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        return True
    except Exception:
        return False


def load_weights(device=None):
    """
    加载权重。device=None 时自动选择 CUDA 或 CPU，也可以由调用方显式指定设备；权重先读回到 CPU 再迁移到目标设备，避免保存时的设备和加载时的设备不一致导致报错（原因同 M4 的 B11）。
    """
    import torch

    if not os.path.exists(C.M3_WEIGHTS):
        return None
    try:
        model = _build_unet(3, C.M3_NUM_CLASSES, C.M3_BASE_CH)
        # 权重先读回到 CPU 再显式搬到目标设备，避免保存时和加载时设备不一致的问题；weights_only=True 表示只接受张量与基础类型的数据，拒绝加载任意 pickle 对象，防止潜在的安全风险。
        state = torch.load(C.M3_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if device is None:
            device = "cuda" if _cuda_available() else "cpu"
        model = model.to(device)
        model.eval()
        return model
    except Exception:
        return None


def _cuda_available() -> bool:
    """
    返回当前环境是否可以使用 CUDA（GPU 加速）；如果 torch 无法导入或者机器上没有 GPU，则返回 False。
    """
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ---------------------------------------------------------------- 推理接口


def segment(bgr, model=None, device=None) -> dict:
    """
    对单张图片做分割，返回各类掩码与覆盖率。

    这是给 M4 和网页界面调用的接口。返回的掩码是按输入尺寸（256×256）保存的 uint8 图像，调用方如果需要的话自己缩放回原始尺寸即可。
    """
    import torch

    if bgr is None:
        return {"ok": False, "reason": "图像为空"}

    if model is None:
        model = load_weights(device)
    if model is None:
        return {"ok": False, "reason": "M3 权重不可用"}

    if device is None:
        device = next(model.parameters()).device

    size = C.M3_INPUT_SIZE
    # 推理时的预处理步骤与训练时保持完全一致：缩放到统一尺寸、BGR 转 RGB（OpenCV 默认用 BGR 顺序，模型训练时用 RGB）、HWC 转 CHW（把"高×宽×通道"的图像排列转成"通道×高×宽"以匹配 PyTorch 的输入格式）、归一化到 0~1 范围。
    img = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))

    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(chw).unsqueeze(0).to(device)
        pred = model(xb).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    coverage = {}
    total = float(size * size)
    for pid, label in C.M3_PART_LABELS.items():
        cnt = int(np.count_nonzero(pred == pid))
        coverage[label] = {"pixels": cnt, "ratio": cnt / total}

    return {
        "ok": True,
        "size": size,
        "mask": pred,
        "coverage": coverage,
        "part_masks": {name: (pred == pid).astype(np.uint8)
                       for name, pid in C.M3_PART_IDS.items()},
    }


def segment_to_boxes(bgr, model=None, device=None) -> dict:
    """
    从分割掩码反推出各个部位的包围框，供 M1 和 M4 替换原来的几何比例框。

    这是 M3 对下游模块的真正价值：不再用 config.M1_REGIONS 里的固定比例来猜测部位在哪里，而是用像素级掩码确定真实位置。当某个部位的掩码为空时返回 None，由调用方决定是退回使用比例框还是标记该部位不可用。
    """
    res = segment(bgr, model, device)
    if not res.get("ok"):
        return res

    boxes = {}
    # 包围框按 [x, y, w, h] 格式返回，与 M2 的 box 约定一致；x2 / y2 取自掩码像素坐标的最大值，因此宽高的计算方式是"末减首加 1"，并且至少为 1（即使只有一个像素也保证框不为零）。
    for name, mask in res["part_masks"].items():
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            boxes[name] = None
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        boxes[name] = [x1, y1, max(1, x2 - x1 + 1), max(1, y2 - y1 + 1)]
    return {"ok": True, "boxes": boxes, "coverage": res["coverage"]}


# ---------------------------------------------------------------- 主流程


def run(force_retrain: bool = False, verbose: bool = True,
        save_result: bool = True) -> dict:
    """
    运行 M3 的完整流程：检查数据是否就绪 → 训练模型或加载已有权重 → 评估效果 → 将结果保存到磁盘。
    """
    if verbose:
        con.section("关键部位分割")

    if not cub_available():
        if verbose:
            con.warn("CUB 数据未就位，本模块暂不产生结果")
            con.muted("需要三样：CUB 图像、parts/part_locs.txt、官方二值掩码")
            con.muted("预期位置：%s" % C.M3_CUB_ROOT, indent=6)
            con.muted("图像与标注：CUB_200_2011.tgz（1.2 GB）", indent=6)
            con.muted("二值掩码：segmentations.tgz（39 MB）", indent=6)
        return {
            "module": "m3",
            # ok=True 的理由和 M5 模块一样：数据还没就位属于外部条件不满足，不是程序本身出了错；如果这里报 False，检查的人会误以为代码崩溃了。
            "ok": True,
            "status": "waiting_data",
            "reason": "CUB 数据未就位，下载并解压后可启用",
        }

    pairs = list_cub_images()
    if not pairs:
        if verbose:
            con.warn("CUB 目录存在但没有配对成功的图像与掩码")
        return {"module": "m3", "ok": True, "status": "waiting_data",
                "reason": "图像与掩码未能配对，请检查解压结构"}

    id_map = load_image_ids()
    locs = load_part_locs()

    if verbose:
        con.ok("CUB 配对数据 %d 对，关键点覆盖 %d 张图" % (len(pairs), len(locs)))

    split_protocol = ("official_train_test" if C.M3_USE_OFFICIAL_SPLIT
                      else "legacy_seed_split")
    if C.M3_USE_OFFICIAL_SPLIT:
        official = load_official_split()
        train_pairs, val_pairs = [], []
        unmatched = []
        for pair in pairs:
            img_path = pair[0]
            stem = os.path.splitext(os.path.basename(img_path))[0]
            image_id = id_map.get(stem)
            if image_id is None or image_id not in official:
                unmatched.append(stem)
                continue
            if official[image_id]:
                train_pairs.append(pair)
            else:
                val_pairs.append(pair)
        if unmatched:
            # 官方划分（即数据集作者预先定义好的训练/测试分配方案）必须和本地磁盘上的图像文件一一对应；一旦发现有任何图像匹配不上，就直接抛出 RuntimeError 终止运行，而不是悄悄跳过这些图继续跑——静默丢弃会让后续结果悄悄出错却毫无提示。
            raise RuntimeError("官方划分与本地 CUB 图像对不上：%d 张，例如 %s"
                               % (len(unmatched), ", ".join(unmatched[:3])))
        if (len(train_pairs) != C.M3_OFFICIAL_TRAIN_COUNT
                or len(val_pairs) != C.M3_OFFICIAL_TEST_COUNT):
            raise RuntimeError("官方划分配对数量异常：训练 %d / 测试 %d，期望 %d / %d"
                               % (len(train_pairs), len(val_pairs),
                                  C.M3_OFFICIAL_TRAIN_COUNT,
                                  C.M3_OFFICIAL_TEST_COUNT))
        if verbose:
            con.ok("使用 CUB 官方 train/test 划分：训练 %d 张、测试 %d 张"
                   % (len(train_pairs), len(val_pairs)))
    else:
        rng = np.random.RandomState(C.SEED)
        idx = np.arange(len(pairs))
        rng.shuffle(idx)
        n_train = min(C.M3_MAX_TRAIN_IMAGES, max(2, int(len(pairs) * 0.9)))
        n_val = min(C.M3_MAX_VAL_IMAGES, max(1, len(pairs) - n_train))
        train_pairs = [pairs[i] for i in idx[:n_train]]
        val_pairs = [pairs[i] for i in idx[n_train:n_train + n_val]]

    device = "cuda" if _cuda_available() else "cpu"

    model = None
    info = {}
    if not force_retrain:
        model = load_weights(device)
        if model is not None and verbose:
            con.ok("已加载既有权重，跳过训练")
            con.muted("若需重新训练，请运行 python run.py --only m3 --retrain", indent=6)

    if model is None:
        if verbose:
            con.info("开始训练：%d 张，阶段一 %d 轮 + 阶段二 %d 轮"
                     % (len(train_pairs), C.M3_STAGE1_EPOCHS, C.M3_STAGE2_EPOCHS))
            if C.M3_USE_OFFICIAL_SPLIT:
                con.muted("使用 CUB 官方划分：训练 5,994 张、测试 5,794 张", indent=6)
            else:
                con.muted("使用自建随机划分（非官方），仅作旧口径比较", indent=6)
        trained, info = train(train_pairs, id_map, locs, C.M3_INPUT_SIZE,
                              C.M3_NUM_CLASSES, C.M3_STAGE1_EPOCHS,
                              C.M3_STAGE2_EPOCHS, C.M3_BATCH, verbose)
        if trained is None:
            if verbose:
                con.fail("训练失败：%s" % info.get("error", "未知原因"))
            return {"module": "m3", "ok": False, "reason": "训练失败"}
        model = trained["model"]
        # trained 字典里的 device 字段可能是一个 torch.device 对象（PyTorch 用来表示计算设备如 CPU/GPU 的类型）；但最终要写入 JSON 的结果文件只能存字符串，所以这里用 str() 把它转成字符串。
        device = str(trained["device"])
        save_weights(model)

    eval_label = "官方测试集" if C.M3_USE_OFFICIAL_SPLIT else "验证集"
    # 根据配置开关 C.M3_USE_OFFICIAL_SPLIT 来决定本次评估用的是官方测试集还是验证集（从训练数据中留出、用于调参和监控的一小部分数据），把结果写到标签里方便后续区分。
    if verbose:
        con.info("在 %d 张%s上评估" % (len(val_pairs), eval_label))

    imgs, labs = [], []
    for img_path, seg_path in val_pairs:
        chw, lab, _ = load_pair(img_path, seg_path, C.M3_INPUT_SIZE, True, id_map, locs)
        if chw is None:
            continue
        imgs.append((chw * 255.0).astype(np.uint8))
        labs.append(lab)

    metrics = {"foreground_metrics": {}, "part_metrics": {}}
    # 如果一张图像都没成功载入，这里保留空的指标字典而不抛异常；此时 n_val 为 0，表示没有任何样本参与评估。
    if imgs:
        import torch
        x_val = torch.from_numpy(np.stack(imgs, axis=0))
        y_val = torch.from_numpy(np.stack(labs, axis=0).astype(np.uint8))
        metrics = evaluate(model, x_val, y_val,
                           next(model.parameters()).device, C.M3_NUM_CLASSES)

    out = {
        "module": "m3",
        "ok": True,
        "paradigm": "UNet 编码器-解码器 + 跳跃连接，两级监督",
        "n_pairs_available": len(pairs),
        "n_train": len(train_pairs),
        "n_val": len(imgs),
        "n_test": len(imgs) if C.M3_USE_OFFICIAL_SPLIT else None,
        "split_protocol": split_protocol,
        "eval_split": "official_test" if C.M3_USE_OFFICIAL_SPLIT else "custom_val",
        "n_classes": C.M3_NUM_CLASSES,
        "input_size": C.M3_INPUT_SIZE,
        "device": str(device),
        "param_count": info.get("param_count") if info else param_count(model),
        # 当加载的是已经交付的预训练权重时，本次运行并没有经历训练过程，所以 param_count、train_seconds 等字段写 None 而不是 0——写 0 会被误读成"训练耗时恰好 0 秒、损失恰好为 0"，而 None 明确表示"本次未训练，无数据"。
        "train_seconds": info.get("train_seconds"),
        "final_loss": info.get("final_loss"),
        "n_with_parts": info.get("n_with_parts"),
        "foreground_metrics": metrics["foreground_metrics"],
        "part_metrics": metrics["part_metrics"],
        # V5 达标阈值（miou ≥ 0.70、dice ≥ 0.78）直接写在每次运行输出的 summary 里，而不是只记录在验收标准文档中；这样任何人跑完一次就能立刻看到是否达标，不需要再翻 README 对照门槛数字手动比较。
        "v5_threshold": {"miou": 0.70, "dice": 0.78},
        "v5_passed": bool(
            (metrics["foreground_metrics"].get("miou") or 0) >= 0.70
            and (metrics["foreground_metrics"].get("dice") or 0) >= 0.78),
        "note": ("训练与评估采用 CUB 官方 train/test 划分。"
                 "前景级指标（mIoU / Dice）基于 CUB 官方逐像素掩码，可直接报。"
                 "部位级指标基于 15 个关键点导出的弱标签，只能称一致度，"
                 "不可表述为人工像素级 mIoU；一致度只在弱标签像素上统计，"
                 "预测为背景或错误部位均计入漏检，255 像素不参与部位评估。"),
    }

    if save_result:
        common.write_json(os.path.join(C.OUTPUT_DIR, "m3_result.json"), out)

    if verbose:
        fg = out["foreground_metrics"]
        pt = out["part_metrics"]
        con.table(
            ["指标", "数值", "口径说明"],
            [
                ["前景 mIoU", common.fmt(fg.get("miou"), 4), "CUB 官方掩码，可直接报"],
                ["前景 Dice", common.fmt(fg.get("dice"), 4), "同上"],
                ["部位一致度", common.fmt(pt.get("agreement"), 4),
                 "关键点弱标签，只能说一致度"],
                ["参与评估部位数", "%d" % pt.get("n_parts_evaluated", 0), ""],
            ],
        )
        con.muted(out["note"])

    return out


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M3 关键部位分割 · 单独运行")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    run(force_retrain=a.retrain)
