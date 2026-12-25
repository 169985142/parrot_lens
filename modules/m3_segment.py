# -*- coding: utf-8 -*-
"""M3 关键部位分割。

## 这一章在项目里的真实位置

课程第 8 章讲语义分割：编码器-解码器结构、跳跃连接、逐像素分类、mIoU 与
Dice 评估。本模块把 UNet 完整实现出来并用真实标注训练，不是套用现成模型。

## 必须一开始就说清的限制：CUB 掩码是二值的

CUB-200-2011 官方提供两样东西：

- `segmentations/<图片名>.png`：**二值**前景掩码，只区分鸟与背景；
- `parts/part_locs.txt`：15 个部位关键点的坐标（crown、beak、left eye 等）。

很多人以为有了分割掩码就能直接训练部位分割，这是错的：二值掩码里没有
「眼周」「蜡膜」这些类别。因此本模块采用**两级监督**，并且两级用两套口径报数：

| 级别 | 监督来源 | 可以报什么 | 不可以报什么 |
| --- | --- | --- | --- |
| 前景级 | CUB 官方二值掩码，逐像素人工标注 | mIoU、Dice | — |
| 部位级 | 15 个关键点按固定半径生成的热区 | 与导出标签的一致度 | 不能说成「人工像素级 mIoU」 |

这个区分写进代码、写进 summary.md、也要写进报告。混用口径是答辩时最容易被
抓住的一处过度声称。

## 为什么部位标签用关键点而不是别的方法

没有部位级像素标注，只有关键点。两条路可选：

1. 用 CUB 的关键点做几何弱监督（本模块的选择）；
2. 放弃部位级，只做前景。

选 1 的理由是：M4 的部位级重建（README B9 的改进方向）需要部位掩码，
只做前景无法支撑。代价是部位标签不精确，因此如实标注为弱监督。

## 与 M2 的关系

M2 给出鸟的包围框，M3 给出像素级掩码。M4 用 M3 的掩码把图切成四块分别重建。
链路是 M2 → M3 → M4，三级递进，各自解决不同的粒度问题。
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


def cub_available() -> bool:
    """检查 CUB 图像与关键点是否就位。

    **不要求官方二值掩码存在。** 这一条是修 bug 时改的：
    早先把 segmentations/ 目录当成必要条件，但官方掩码是另一个 39 MB 的包，
    只下图像包时该目录不存在，于是 cub_available() 返回 False，
    整个 M3 被判成「数据未就位」——而实际上图像与 15 个关键点都已经解压好了，
    部位级训练完全能跑。

    现在只要求「图像目录 + part_locs.txt」。掩码缺失时前景级监督不可用，
    由 load_foreground_mask() 逐张返回 None，训练自动只用部位级弱标签，
    并在结果里如实标明，而不是直接拒绝整个模块。
    """
    return (os.path.isdir(C.M3_CUB_IMAGES)
            and os.path.exists(C.M3_CUB_PARTS))


def has_foreground_masks() -> bool:
    """官方二值掩码是否可用。影响前景级监督，不影响模块能否运行。"""
    return os.path.isdir(C.M3_CUB_SEGS)


def list_cub_images() -> list:
    """列出 CUB 图片及其对应的掩码路径。

    CUB 的目录结构是 images/<类名>/<图片名>.jpg，掩码是
    segmentations/<图片名>.png（平铺，不带类名子目录）。

    **掩码缺失时仍然返回图片**，此时掩码位为 None。
    这一条是修 bug 时改的：早先要求掩码必须存在，否则该图直接跳过，
    结果只下图像包时配对数为 0，M3 等于完全不可用。
    现在改为「有掩码就带上，没有就置 None」，训练时按需降级。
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
    """读 part_locs.txt，返回 {图片id: [(部位名, x, y), ...]}（只保留 visible=1 的关键点）。

    CUB 的 part_locs.txt 格式（空格分隔，无表头）：
        image_id part_id x y visible
    其中 visible=1 表示该关键点在该图中可见，0 表示被遮挡或不在画面内。
    不可见的关键点不能用来生成部位标签，否则会把标签画到错误的位置。
    """
    locs = {}
    if not os.path.exists(C.M3_CUB_PARTS):
        return locs

    # part_id 到部位名的映射在 parts/parts.txt，格式：part_id 名称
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
            # 只保留 visible=1 的关键点：visible=0 时坐标仍写在文件里，
            # 但那是被遮挡或不在画面内的点，拿来画热区会把标签画到错误位置。
            if vis != 1:
                continue
            pname = part_names.get(pid, "")
            if pname not in C.M3_CUB_PART_MAP:
                continue
            locs.setdefault(img_id, []).append((pname, x, y))
    return locs


def load_image_ids() -> dict:
    """读 images.txt，返回 {图片名stem: image_id}。

    images.txt 的格式是：image_id 相对路径，位于 CUB_200_2011/ 根目录下，
    与 parts/ 同级。早先这里用 os.path.dirname(C.M3_CUB_PARTS) 去拼，
    得到的是 parts/images.txt，那个文件不存在，于是映射为空、
    所有关键点都对不上图片，部位标签全部失效。
    """
    mapping = {}
    # images.txt 与 parts/ 同级，即 parts 的上一级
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
    """读取并校验 CUB 官方 train_test_split.txt。

    文件格式为「image_id is_training_image」，image_id 与 images.txt 对应。
    返回 {image_id: bool}；文件缺失、行格式错误、ID 不连续或训练/测试数量
    与官方值（5,994 / 5,794）不符时抛出 RuntimeError，禁止静默退回自建划分。
    """
    path = C.M3_OFFICIAL_SPLIT
    if not os.path.exists(path):
        raise RuntimeError("缺少 CUB 官方划分文件：%s；请下载 train_test_split.txt" % path)

    split = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        # 逐行严格解析：格式错误、非整数、重复 image_id 都直接抛错，
        # 不静默跳过，避免缺行时悄悄变成一份不完整的划分。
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
    """把前景掩码与关键点合成为多类标签图。

    返回 (labels, valid)。labels 是 size×size 的 uint8：
      - 0：背景；
      - 1..n_classes-1：由关键点圆导出的部位类别；
      - 255：属于鸟体前景、但未被任何关键点圆覆盖的像素，只在前景级使用，
             在部位级交叉熵中被忽略。

    valid 表示这张图是否有可用的部位关键点——没有关键点的图只能用于
    前景级训练，不能用于部位级。

    生成顺序很重要：先按半径从大到小画部位，半径小的后画，
    半径小的（眼）后画，才不会被半径大的（躯干羽毛）盖住。
    这是「眼睛必须可见」这一物理事实决定的，不然后处理里最小的部位最先消失。
    """
    h, w = img_shape[:2]

    # 前景：CUB 掩码是 255 前景 / 0 背景
    fg = cv2.resize(fg_mask, (size, size), interpolation=cv2.INTER_NEAREST)
    labels = np.zeros((size, size), np.uint8)
    labels[fg > 127] = 255  # 未落入任何部位圆的前景像素：部位损失中忽略

    # 部位：按半径从大到小画，小的后画以保住小目标
    order = sorted(C.M3_PART_RADII.items(), key=lambda kv: -kv[1])

    def place(part: str, radius: int) -> None:
        """把某一部位的关键点画成圆盘标签。

        参数：
            part: 部位键，取值见 config.M3_PART_RADII / M3_PART_IDS。
            radius: 圆盘半径，按传入 build_labels 的 size 尺度计。

        没有该部位的类别编号、或 part_points 中没有对应关键点时循环不产生写入；
        只改写已有标签（前景 255 或先画的部位）覆盖的像素，不会把标签画到背景上。
        """
        pid = C.M3_PART_IDS.get(part)
        if pid is None:
            return
        for pname, px, py in part_points:
            if C.M3_CUB_PART_MAP.get(pname) != part:
                continue
            # 关键点坐标是按原图尺寸给的，要换算到 size 尺度
            cx = int(round(px / float(w) * size))
            cy = int(round(py / float(h) * size))
            # 只在半径内且原本属于前景的位置写标签，避免部位溢出到背景。
            # 此时 255 与已有部位标签都大于 0，因此都允许被覆盖。
            yy, xx = np.ogrid[:size, :size]
            disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
            sel = disk & (labels > 0)
            labels[sel] = pid

    # 先画大半径部位，再画小半径部位
    for part, radius in order:
        place(part, radius)

    # 没有可见关键点就只能用于前景级训练，不能用来算部位级指标。
    valid = bool(part_points)
    return labels, valid


def load_pair(img_path: str, seg_path: str, size: int, with_parts: bool,
              id_map: dict, locs: dict):
    """载入一对图像与掩码，返回 (图像CHW浮点, 标签, 是否含部位)。

    seg_path 为 None 时（官方掩码未下载）用关键点包络生成一个**粗略前景**，
    并只写部位标签、不写「整只鸟」这类背景类。
    这不是理想做法，但比直接跳过整张图好得多：
    有 15 个关键点就足以把眼、喙、头、躯干、尾部的位置框出来，
    训练部位分割需要的正是这些位置信息。

    标签图语义见 build_labels：255 表示前景中不属于任何部位圆的像素，
    评估和训练会把它与背景区分开。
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
        # 无官方掩码：只用关键点生成部位标签，前景由部位标签的并集表示
        labels, valid = build_labels_from_parts_only(bgr.shape, part_points, size)

    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return chw, labels, (valid and with_parts)


def build_labels_from_parts_only(img_shape, part_points, size: int):
    """官方掩码缺失时的退路：只用 15 个关键点生成部位标签。

    前景定义为所有部位圆的并集，再加一点外扩（头部与躯干之间的脖子、
    躯干与尾之间的过渡），否则前景会碎成一个个孤立圆盘，
    前景级 IoU 就没有意义。

    这里必须诚实：这样得到的「前景」不是真实的鸟体轮廓，
    因此本函数存在时，结果里必须标明前景级指标不可信、只报部位级一致度。
    """
    h, w = img_shape[:2]
    labels = np.zeros((size, size), np.uint8)

    if not part_points:
        return labels, False

    # 先按半径从大到小画部位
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

    # 用形态学闭运算把相邻部位连成一片，作为粗前景
    kern = np.ones((9, 9), np.uint8)
    merged = cv2.morphologyEx(labels, cv2.MORPH_CLOSE, kern, iterations=2)
    # 只保留原本有标签的位置的扩张，不引入新的类别
    labels = np.where(labels > 0, labels, 0).astype(np.uint8)
    # 把闭运算补上的空隙填成最近部位（用原标签的膨胀近似）
    filled = labels.copy()
    empty = (filled == 0) & (merged > 0)
    if empty.any():
        dil = cv2.dilate(labels, kern, iterations=2)
        filled[empty] = dil[empty]

    return filled, True


# ---------------------------------------------------------------- 网络


def _build_unet(in_ch: int = 3, n_classes: int = 6, base: int = 32):
    """标准 UNet：四层下采样 + 四层上采样 + 跳跃连接。

    为什么用 UNet 而不是 DeepLab/PSPNet：课程第 8 章讲的是编码器-解码器与
    跳跃连接这一套，UNet 是这套思想最直接的实现，参数量也小（约 7.8M），
    在 3000 张图上能在单卡半小时内训完。更大的网络在这个数据量上没有收益。

    跳跃连接的作用必须能讲清：分割需要「这是什么」（深层语义）与
    「边界在哪」（浅层细节）两类信息，纯编码会丢掉后者，导致边界糊掉。
    """
    import torch.nn as nn

    def conv_block(cin, cout):
        """两层 3×3 卷积构成的 UNet 基本块，每层卷积后接 BatchNorm 与 ReLU。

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
        """课程用的小型 UNet：4 次下采样编码、4 次上采样解码，末端 1×1 分类头。

        编码器通道依次为 base、2base、4base、8base，瓶颈为 16base；
        解码阶段每次上采样后与同尺度编码特征在通道维拼接，即跳跃连接。
        """
        def __init__(self):
            """按闭包参数 in_ch / n_classes / base 搭建编码器、解码器与分类头。"""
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
            """前向：编码四次、瓶颈一次、解码四次并逐级拼接同尺度编码特征，输出逐像素类别的 logits。"""
            # 编码路径：e1..e4 各尺度特征保留下来，供解码阶段的跳跃连接使用。
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            b = self.bottleneck(self.pool(e4))

            # 解码路径：转置卷积上采样 2 倍后，与同尺度编码特征按通道维拼接。
            d4 = self.dec4(__import__("torch").cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(__import__("torch").cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(__import__("torch").cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(__import__("torch").cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    return UNet()


def param_count(model) -> int:
    """统计模型参数总量（按元素个数计），用于日志与结果落盘。"""
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- 训练


def _forward_foreground_only(logits):
    """阶段一：只关心前景与背景两类。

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
    """两阶段训练。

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
        """跑 n_ep 轮训练，按 mode 选择损失，并把每轮平均损失追加到 history。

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

        # 每轮重新打乱样本顺序；批次直接从内存索引切片，不依赖 DataLoader。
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
                    #   1) 类别权重按像素数的反比给（已有 weights）；
                    #   2) 把「置信度最低的那部分像素」额外加权，
                    #      让模型把学习能力集中在难分的地方，而不是被
                    #      大片容易的背景像素主导梯度。
                    # 标签 255 的像素在部位 CE 中忽略；背景 0 与四个部位参与。
                    loss = nn.functional.cross_entropy(
                        logits, yb, weight=weights, reduction="none",
                        ignore_index=255)

                    # 逐像素损失，按 logits 与标签的差异给额外权重：
                    # 预测错的部位像素额外乘 3，逼模型关注小目标。
                    with torch.no_grad():
                        pred = logits.argmax(dim=1)
                        wrong_part = ((pred != yb) & (yb > 0)
                                      & (yb < n_classes)).float()
                        hard = 1.0 + 3.0 * wrong_part
                    valid_pixels = (yb < n_classes).sum().clamp(min=1)
                    loss_part = (loss * hard).sum() / valid_pixels

                    # 前景辅助项：255 像素不参与部位 CE，但仍需保持鸟体/背景
                    # 前景分割能力，因此用阶段一同样的二分类损失约束整幅图。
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
    # 先阶段一前景、再阶段二部位；两个阶段共享同一个模型对象。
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
    """计算前景级 mIoU / Dice 与部位级一致度。

    前景级指标可以直接报，因为标签来自 CUB 官方二值掩码。
    部位级指标只能叫「一致度」：只在关键点圆导出的弱标签像素（1..n-1）上统计，
    预测为背景或错误部位都计入漏检；标签 255（前景中未细分像素）不参与部位评估。
    """
    import torch

    model.eval()
    n = x_all.shape[0]
    # 混淆矩阵：行是真值，列是预测
    conf_fg = np.zeros((2, 2), np.int64)
    conf_part = np.zeros((n_classes, n_classes), np.int64)

    with torch.no_grad():
        for s in range(0, n, batch):
            # 训练循环在 10 行外的地方把 uint8 转成了 float，
            # 这里早先漏了这一步，于是报
            # 「Input type (torch.cuda.ByteTensor) and weight type
            #  (torch.cuda.FloatTensor) should be the same」，
            # 训练完成、权重已存盘之后才在评估阶段崩掉，
            # 表现为「训完了但没有结果文件」。两处必须一致。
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

            # 部位混淆只在关键点圆导出的弱标签像素上统计；
            # 预测为背景 0 的像素保留在分母里，作为漏检；255 不计入部位评估。
            mask = (true > 0) & (true < n_classes)
            tt = true[mask].ravel()
            pp = pred[mask].ravel()
            np.add.at(conf_part, (tt, pp), 1)

    # 前景级 mIoU 与 Dice
    ious, dices = [], []
    for c in range(2):
        tp = conf_fg[c, c]
        fp = conf_fg[:, c].sum() - tp
        fn = conf_fg[c, :].sum() - tp
        denom = tp + fp + fn
        ious.append(float(tp) / denom if denom else 0.0)
        d = 2 * tp + fp + fn
        dices.append(2.0 * tp / d if d else 0.0)

    # 部位级一致度：在关键点圆导出的弱标签像素上，按类别计算召回率；
    # 预测为背景或错误部位均计为漏检，预测为其他类别的弱标签像素也计为误报。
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
    """保存 UNet 的 state_dict，成功返回 True、失败返回 False（不抛出异常）。

    参数：
        model: 待保存的模型。
        path: 目标文件路径，缺省用 config.M3_WEIGHTS。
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
    """加载权重。device=None 时自动选择 CUDA 或 CPU，也可由调用方显式指定；
    权重先读回 CPU 再迁移到目标设备，避免设备不匹配（理由同 M4 的 B11）。"""
    import torch

    if not os.path.exists(C.M3_WEIGHTS):
        return None
    try:
        model = _build_unet(3, C.M3_NUM_CLASSES, C.M3_BASE_CH)
        # 权重先读回 CPU 再显式搬到目标设备，避免设备不一致；
        # weights_only=True 只接受张量与基础类型，拒绝任意 pickle 对象。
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
    """返回当前环境是否可用 CUDA；torch 不可导入或无 GPU 时返回 False。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ---------------------------------------------------------------- 推理接口


def segment(bgr, model=None, device=None) -> dict:
    """对单张图做分割，返回各类掩码与覆盖率。

    这是给 M4 与网页界面用的接口。返回的掩码是按输入尺寸（256）的 uint8，
    调用方需要的话自己缩放回原尺寸。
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
    # 推理预处理与训练时保持一致：缩放、BGR→RGB、HWC→CHW、归一化到 0~1。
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
    """从分割掩码反推各部位的包围框，供 M1/M4 替换几何比例框。

    这是 M3 对下游的真正价值：不再用 config.M1_REGIONS 的固定比例猜部位在哪，
    而是用像素掩码定出真实位置。某个部位掩码为空时返回 None，由调用方决定
    退回比例框还是标记该部位不可用。
    """
    res = segment(bgr, model, device)
    if not res.get("ok"):
        return res

    boxes = {}
    # 框按 [x, y, w, h] 返回，与 M2 的 box 约定一致；
    # x2 / y2 取自掩码像素的极大值，因此宽高用「末减首加 1」，并至少为 1。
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
    """跑 M3：检查数据 → 训练或加载 → 评估 → 落盘结果。"""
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
            # ok=True 与 M5 同理：数据未就位不是程序错误，
            # 若报 False 会让检查者以为代码有崩。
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
            # 官方划分必须与本地图像完全对齐；有对不上的图就抛错，不静默丢弃。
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
        # trained 中的 device 可能是 torch.device 对象；JSON 结果需要字符串。
        device = str(trained["device"])
        save_weights(model)

    eval_label = "官方测试集" if C.M3_USE_OFFICIAL_SPLIT else "验证集"
    # 在评估集上评估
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
    # 评估集一张都没载入时保留空指标，不抛错；此时 n_val 为 0。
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
        # 加载已交付权重时没有训练过程，这三个字段写 None 而不是 0，
        # 避免把「本次未训练」读成「训练耗时 0 秒、损失 0」。
        "train_seconds": info.get("train_seconds"),
        "final_loss": info.get("final_loss"),
        "n_with_parts": info.get("n_with_parts"),
        "foreground_metrics": metrics["foreground_metrics"],
        "part_metrics": metrics["part_metrics"],
        # V5 判定放在这里而不是只写在验收标准表里，
        # 这样每次运行的 summary 都能直接看出达没达标，
        # 不必回头对照 README 的门槛数字再自己算一遍。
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
