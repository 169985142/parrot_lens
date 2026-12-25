# -*- coding: utf-8 -*-
"""M4 外观异常判别（单类范式）。

这是项目的核心模块。设计上有一个必须讲清楚的根本约束，它决定了整个方法。

## 约束：只有健康样本，没有病鸟样本

项目手上是 97 张真实拍摄的健康鹦鹉照片，没有任何病鸟照片。原因不是没找，
而是家养鹦鹉的患病影像涉及隐私与伦理，且个体病例稀缺，无法在课程周期内获得。

这直接排除了监督式二分类——没有负类，就没有可学的判别边界。

## 方法：单类，学习「正常」的分布

采用自编码器（autoencoder）：
  1. 只用健康样本训练，目标是把输入重建回自身；
  2. 模型因此学会「健康鹦鹉的外观规律」；
  3. 推理时，若一张图的重建误差显著高于健康样本的重建误差分布，
     说明它不符合已学到的规律，标记为异常。

这个思路的合理性在于：健康状态是一个相对紧凑的分布，而异常状态是开放集合
（可能是眼周红肿、羽毛缺损、蜡膜结痂……形态各异）。用一个模型
去覆盖一个紧凑分布，比用分类器去划分一个开放集合要可行得多。

## 已知局限，必须写进报告

1. **重建误差不专门针对部位。** 它衡量的是整体外观偏离。因此本模块的输出
   需要与 M1 的部位级指标配合使用：M1 给出「哪个部位」，M4 给出「整体是否
   反常」，两者互补。
2. **无法报告召回率。** 没有真实病鸟照片，任何召回数字都只能来自人造扰动。
   本模块只报告误报率及其置信区间。
3. **样本量小。** 97 张训练一个自编码器属于极小样本，模型容量必须刻意压低，
   否则会直接记住训练集，导致任何输入的误差都很低，判别力失效。
   这是本模块最需要小心的地方，代码里用早停与极小瓶颈层来对冲。
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C
from utils import common, console as con, imio, metrics


# ---------------------------------------------------------------- 数据准备


def build_input(bgr, size: int = None) -> tuple:
    """把一张图转成自编码器的输入张量。

    这里刻意做了两件事，都是为了防止模型走捷径：

    1) **裁到主体框**。若直接喂整图，模型可以用背景（沙发、笼子、墙纸）来
       重建，这些背景在健康与异常样本上都存在，会稀释真正的鸟体信号。
       裁到检测框后，模型只能看鸟本身。

    2) **统一尺寸并降采样到 96×96**。分辨率越低，模型能记住的细节越少，
       在小样本下泛化反而更稳。96 是权衡：再低则眼部细节丢失（而眼周正是
       关键部位），再高则参数爆炸。

    返回 (归一化后的 float32 数组 [0,1], 裁切区域说明)。
    """
    size = C.M4_INPUT_SIZE if size is None else size

    import cv2

    img = imio.resize_max_side(bgr, C.PREP_MAX_SIDE)

    # 用 M2 检测框裁剪；失败则退回整图，并标记降级
    source = "detector"
    try:
        from modules import m2_detector
        det = m2_detector.detect(img)
        if det.get("ok"):
            x, y, w, h = det["box"]
            # 外扩 8%，避免把鸟的边缘（喙尖、尾梢）切掉
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.08)
            H, W = img.shape[:2]
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(W, x + w + pad_x)
            y2 = min(H, y + h + pad_y)
            if x2 - x1 > 32 and y2 - y1 > 32:
                img = img[y1:y2, x1:x2]
            else:
                source = "full(框过小)"
        else:
            source = "full(未检出)"
    except Exception:
        source = "full(检测器不可用)"

    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    arr = img[:, :, ::-1].astype(np.float32) / 255.0  # BGR → RGB
    arr = np.transpose(arr, (2, 0, 1))                # HWC → CHW
    return arr, source


def build_part_input(bgr, size: int = None, use_m3: bool = True) -> tuple:
    """部位级重建的输入：按 M3 掩码把鸟裁成三个部位，各拼成一张小图。

    这是 README B9 记录的核心改进。原来的整体重建有一个根本缺陷：
    自编码器学的是「整只鸟长什么样」，而健康鹦鹉个体之间的差异极大——
    不同品种、不同羽色、不同姿态。模型把**个体差异误判为异常**，
    这就是误报率 20.4% 高过手工指标的原因。

    部位级重建针对这一点：每个部位单独建模，个体差异被该部位自身的
    基线吸收，只留下「这个部位相对正常状态的偏离」。羽色差异在眼周和
    蜡膜上影响很小，在躯干羽毛上则由该部位自己的分布吸收掉。

    返回 (张量数组 [3, C, S, S], 说明字典)。若 M3 权重不可用，
    退回按主体框几何比例切分，并在说明里标明降级——不假装有掩码。
    """
    size = C.M4_INPUT_SIZE if size is None else size

    import cv2

    img = imio.resize_max_side(bgr, C.PREP_MAX_SIDE)
    if img is None:
        return None, {"source": "failed", "reason": "图像为空"}

    parts = ["eye", "cere", "plumage"]
    note = {"source": "m3_mask", "parts": parts}

    boxes = None
    if use_m3:
        try:
            from modules import m3_segment
            seg = m3_segment.segment_to_boxes(img)
            if seg.get("ok"):
                boxes = seg.get("boxes", {})
        except Exception:
            boxes = None

    # 部位框的来源分三档，降级时必须如实标注，不能让下游以为用的是掩码
    if boxes and any(boxes.get(p) for p in parts):
        note["source"] = "m3_mask"
        # M3 的框是在 256 尺度上算的，要换算回当前图像尺寸
        h, w = img.shape[:2]
        sx = w / float(C.M3_INPUT_SIZE)
        sy = h / float(C.M3_INPUT_SIZE)
        boxes = {k: ([int(v[0] * sx), int(v[1] * sy),
                     max(1, int(v[2] * sx)), max(1, int(v[3] * sy))]
                     if v else None) for k, v in boxes.items()}
    else:
        # 降级一：退回 M2 主体框 + 几何比例（与 M1 的 M1_REGIONS 同源）
        note["source"] = "detector_geometry"
        h, w = img.shape[:2]
        subj = None
        try:
            from modules import m2_detector
            det = m2_detector.detect(img)
            if det.get("ok"):
                subj = det["box"]
        except Exception:
            subj = None
        if subj is None:
            subj = [0, 0, w, h]
            note["source"] = "full_image_geometry"
        x, y, bw, bh = subj
        boxes = {}
        for p in parts:
            rx, ry, rw, rh = C.M1_REGIONS.get(p, (0.0, 0.0, 1.0, 1.0))
            x1 = max(0, int(x + rx * bw))
            y1 = max(0, int(y + ry * bh))
            boxes[p] = [x1, y1, max(1, int(rw * bw)), max(1, int(rh * bh))]

    arrs = []
    for p in parts:
        box = boxes.get(p)
        if not box:
            # 该部位掩码为空。用一小块中灰占位，而不是拿别的部位顶替，
            # 这样「这个部位缺失」在下游是可检测的，不会被伪装成正常。
            patch = np.full((size, size, 3), 128, np.uint8)
            note.setdefault("missing_parts", []).append(p)
        else:
            bx, by, bwd, bht = box
            H, W = img.shape[:2]
            # 把框夹到当前图像范围内，并保证宽高至少为 1，避免裁出空 patch。
            x1 = max(0, min(bx, W - 1))
            y1 = max(0, min(by, H - 1))
            x2 = max(x1 + 1, min(bx + bwd, W))
            y2 = max(y1 + 1, min(by + bht, H))
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                patch = np.full((size, size, 3), 128, np.uint8)
                note.setdefault("missing_parts", []).append(p)
        patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
        rgb = patch[:, :, ::-1].astype(np.float32) / 255.0
        arrs.append(np.transpose(rgb, (2, 0, 1)))

    return np.stack(arrs, axis=0), note


def load_dataset(paths) -> tuple:
    """批量载入，返回 (张量数组, 来源统计)。"""
    arrs = []
    sources = {}
    for p in paths:
        bgr = imio.imread(p)
        if bgr is None:
            continue
        arr, src = build_input(bgr)
        arrs.append(arr)
        sources[src] = sources.get(src, 0) + 1
    if not arrs:
        return np.zeros((0, 3, C.M4_INPUT_SIZE, C.M4_INPUT_SIZE), np.float32), {}
    return np.stack(arrs, axis=0), sources


def load_part_dataset(paths, use_m3: bool = True) -> tuple:
    """批量载入部位级输入。

    返回 (张量数组 [N, 3, C, S, S], 来源统计, 缺失部位计数)（当前 3 个有效部位）。
    与 load_dataset 的区别是每个样本多一个「部位」维度。
    """
    arrs = []
    sources = {}
    missing = {}
    for p in paths:
        bgr = imio.imread(p)
        if bgr is None:
            continue
        arr, note = build_part_input(bgr, use_m3=use_m3)
        if arr is None:
            continue
        arrs.append(arr)
        src = note.get("source", "unknown")
        sources[src] = sources.get(src, 0) + 1
        for mp in note.get("missing_parts", []):
            missing[mp] = missing.get(mp, 0) + 1
    if not arrs:
        return (np.zeros((0, 3, 3, C.M4_INPUT_SIZE, C.M4_INPUT_SIZE), np.float32),
                {}, {})
    return np.stack(arrs, axis=0), sources, missing

    # 待确认：以上 return 之后的代码不可达（与 load_dataset 重复），疑似遗留；
    # 本次只记录，不删除也不改动。
    arrs = []
    sources = {}
    for p in paths:
        bgr = imio.imread(p)
        if bgr is None:
            continue
        arr, src = build_input(bgr)
        arrs.append(arr)
        sources[src] = sources.get(src, 0) + 1
    if not arrs:
        return np.zeros((0, 3, C.M4_INPUT_SIZE, C.M4_INPUT_SIZE), np.float32), {}
    return np.stack(arrs, axis=0), sources


# ---------------------------------------------------------------- 网络


def _build_model():
    """构建一个刻意很小的卷积自编码器。

    为什么小：97 张样本训练一个自编码器，容量稍大就会直接记住训练集。
    记忆的后果很隐蔽——所有输入（包括异常图）的重建误差都会很低，
    判别力消失，但表面上看训练损失收敛得很好。

    因此编码器只压到 64 维潜变量，解码器用最近邻上采样而不是转置卷积
    （后者容易产生棋盘格伪影，在小数据上更明显）。
    """
    import torch
    import torch.nn as nn

    class Encoder(nn.Module):
        """编码器：三次 stride=2 卷积把 96×96 输入降到 12×12，再经全局平均池化与全连接得到 latent 向量。"""
        def __init__(self, latent=64):
            """参数：latent 为瓶颈向量维度，默认 64。"""
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1),   # 96 → 48
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 48 → 24
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 48, 3, stride=2, padding=1),  # 24 → 12
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(48, latent),
            )

        def forward(self, x):
            """前向：返回每张图的 latent 向量，形状 [B, latent]。"""
            return self.net(x)

    class Decoder(nn.Module):
        """解码器：latent 经全连接展开为 48×12×12 特征图，再用最近邻上采样逐级恢复到 96×96。"""
        def __init__(self, latent=64):
            """参数：latent 为瓶颈向量维度，须与 Encoder 一致，默认 64。"""
            super().__init__()
            self.fc = nn.Linear(latent, 48 * 12 * 12)
            self.net = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),  # 12 → 24
                nn.Conv2d(48, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="nearest"),  # 24 → 48
                nn.Conv2d(32, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="nearest"),  # 48 → 96
                nn.Conv2d(16, 3, 3, padding=1),
                nn.Sigmoid(),
            )

        def forward(self, z):
            """前向：latent → 重建图像 [B, 3, 96, 96]，末端 Sigmoid 把输出限制在 0~1。"""
            x = self.fc(z).view(-1, 48, 12, 12)
            return self.net(x)

    class AutoEncoder(nn.Module):
        """编码器 + 解码器的自编码器封装，另提供只取潜变量的 encode()。"""
        def __init__(self, latent=64):
            """参数：latent 为潜变量维度，编码器与解码器共用同一取值。"""
            super().__init__()
            self.enc = Encoder(latent)
            self.dec = Decoder(latent)

        def forward(self, x):
            """前向：先编码再解码，返回重建图像。"""
            return self.dec(self.enc(x))

        def encode(self, x):
            """只做编码，返回潜变量而不重建。"""
            return self.enc(x)

    return AutoEncoder(C.M4_LATENT_DIM)


def train(paths, epochs: int = None, verbose: bool = True) -> tuple:
    """只用健康样本训练自编码器。

    训练策略有三处刻意设计：

    1) **早停**。监控训练损失的滑动平均，若连续若干轮不再下降就停。
       小样本下继续训练只会加深记忆。

    2) **不用验证集选模型**。因为没有负类样本，验证集只能验证「重建得好不好」，
       而重建得好恰恰是过拟合的表现。所以改为按「重建误差分布的分散度」
       选模型：过于集中说明模型在记忆，过于发散说明没学到东西。

    3) **固定种子**。保证两次运行结果一致，这是验收项 V10 的前提。
    """
    import torch
    import torch.nn as nn

    epochs = C.M4_EPOCHS if epochs is None else epochs

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    data, sources = load_dataset(paths)
    if data.shape[0] == 0:
        # 这里不能只返回一句「没有可用样本」。数据加载为空有多种原因
        # （路径类型错、图片读不出、全部被裁切失败），若不区分，
        # 上层只会看到「训练失败」，排查时无从下手。
        detail = {
            "n_paths": len(paths),
            "sample_first_path": os.path.basename(str(paths[0])) if paths else "",
            "first_path_type": type(paths[0]).__name__ if paths else "",
        }
        return None, {"error": "数据加载为空", "detail": detail}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model().to(device)
    tensor = torch.from_numpy(data).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=C.M4_LR)
    criterion = nn.MSELoss()

    history = []
    best_state = None
    best_spread = -1.0

    n = tensor.shape[0]
    batch = min(C.M4_BATCH, n)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x = tensor[idx]
            recon = model(x)
            loss = criterion(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * idx.shape[0]
        avg_loss = total / n
        history.append(avg_loss)

        # 每轮评估一次重建误差的分散度，用于挑模型
        if ep % 5 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                errs = per_sample_error(model, tensor, device)
            spread = float(np.std(errs) / (np.mean(errs) + 1e-8))
            # 分散度太低说明在记忆（所有样本误差都很小且接近），
            # 太高说明没收敛。取中庸者。
            score = -abs(spread - 0.35)
            if score > best_spread:
                best_spread = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

            if verbose:
                con.muted("轮次 %2d  损失 %.6f  误差均值 %.6f  分散度 %.3f"
                          % (ep, avg_loss, float(np.mean(errs)), spread))

        # 早停：最近 15 轮损失下降不足千分之一
        if ep > 20 and len(history) > 15:
            recent = history[-15:]
            if max(recent) - min(recent) < max(1e-6, min(recent) * 1e-3):
                if verbose:
                    con.muted("第 %d 轮触发早停：损失已连续 15 轮无显著下降" % ep)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        errs = per_sample_error(model, tensor, device)

    info = {
        "n_train": int(n),
        "epochs_run": len(history),
        "final_loss": float(history[-1]) if history else 0.0,
        "sources": sources,
        "device": str(device),
        "param_count": int(sum(p.numel() for p in model.parameters())),
    }
    return {"model": model, "errors": errs, "device": device, "tensor": tensor}, info


def per_part_error(model, tensor, device) -> np.ndarray:
    """逐样本、逐部位的重建误差，返回形如 [N, 3] 的数组。

    与 per_sample_error 的区别是把「部位」这一维保留下来。
    tensor 的形状是 [N, 3, C, S, S]，三个部位分别在 axis=1 上，
    每个部位单独过一遍自编码器，各自算 MSE。

    为什么要逐部位分开算：整体误差会把三个部位混在一起，
    眼周的一点点红被躯干羽色的大差异淹没，异常信号就消失了。
    分开之后，每个部位与自己的健康基线比，个体差异被吸收。
    """
    # 注：device 参数当前未使用；函数直接按 tensor 所在设备前向，
    # 调用方须保证 tensor 与 model 在同一设备上。
    import torch

    model.eval()
    n, n_parts = tensor.shape[0], tensor.shape[1]
    out = np.zeros((n, n_parts), np.float32)
    batch = 32

    with torch.no_grad():
        for i in range(0, n, batch):
            for p in range(n_parts):
                x = tensor[i:i + batch, p]          # [B, C, S, S]
                recon = model(x)
                e = ((recon - x) ** 2).mean(dim=(1, 2, 3))
                out[i:i + batch, p] = e.cpu().numpy()
    return out


def per_sample_error(model, tensor, device) -> np.ndarray:
    """逐样本重建误差（MSE）。

    用逐样本 MSE 而不是全图单一标量，是为了后续可以做「空间误差图」，
    定位到具体是哪一块区域重建得不好。这正是可解释性的落点：
    不只说「这张图异常」，还能说「异常集中在头部区域」。
    """
    # 注：device 参数当前未使用；函数直接按 tensor 所在设备前向，
    # 调用方须保证 tensor 与 model 在同一设备上。
    import torch

    model.eval()
    errs = []
    batch = 32
    n = tensor.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch):
            x = tensor[i:i + batch]
            recon = model(x)
            # 按样本、按通道、按空间求均值，得到每个样本一个标量
            e = ((recon - x) ** 2).mean(dim=(1, 2, 3))
            errs.extend(e.cpu().numpy().tolist())
    return np.asarray(errs, dtype=np.float32)


def spatial_error_map(model, tensor_one, device):
    """生成单张图的空间重建误差热力图。

    返回 (H, W) 的误差图，用于可视化「模型在哪里重建得最差」。
    这一张图在答辩时非常有用：它把「为什么判异常」从抽象数字
    变成一张能指着讲的热力图。
    """
    import torch

    model.eval()
    with torch.no_grad():
        x = tensor_one.unsqueeze(0).to(device)
        recon = model(x)
        e = ((recon - x) ** 2).mean(dim=1)[0].cpu().numpy()
    return e


def save_weights(model, path: str = None) -> bool:
    """保存模型权重。

    只存 state_dict 而不是整个模型对象。存整个对象会把模块路径一并序列化，
    换一台机器或改了目录名就加载失败，这是交付场景里最常见的坑。
    """
    import torch

    path = path or C.M4_WEIGHTS
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)
        return True
    except Exception:
        return False


def load_weights(path: str = None, device=None):
    """加载已保存的权重。找不到就返回 None，由调用方决定是否重训。

    **必须显式把模型搬到 device 上**。torch.load 默认把权重恢复到 CPU，
    而推理时输入张量在 GPU 上，两者设备不一致会抛
    「Input type (cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same」。

    这个错误不会在训练路径上暴露（训练时模型本来就在 GPU 上），
    只在「加载既有权重后直接推理」时出现。因此单独跑训练能通过，
    走完整流程（此时权重已存在）反而失败——这类「只在第二次运行时出现」
    的缺陷最容易漏掉。
    """
    import torch

    path = path or C.M4_WEIGHTS
    if not os.path.exists(path):
        return None
    try:
        model = _build_model()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        if device is None:
            device = "cuda" if _cuda_available() else "cpu"
        model = model.to(device)
        model.eval()
        return model
    except Exception:
        return None


def run(force_retrain: bool = False, verbose: bool = True,
        save_result: bool = True) -> dict:
    """跑 M4：划分数据、训练（或加载权重）、定阈值、评估误报率。

    评估纪律与 M1 完全一致，这是刻意保持的一致：
      - 97 张按固定种子分成标定集与评估集，两半严格不重叠；
      - 模型只在标定集上训练；
      - 阈值取标定集重建误差的高分位，把误报率设计控制在设定值；
      - 只在评估集上测误报率，并报 Wilson 置信区间。

    若把训练集与评估集混用，自编码器会因记忆而给出极低的重建误差，
    误报率会假性趋近于零，但那毫无意义。
    """
    if verbose:
        con.section("外观异常判别")

    healthy, _abnormal = _load_healthy_paths()
    if not healthy:
        if verbose:
            con.warn("没有可用的健康样本")
        return {"module": "m4", "ok": False, "reason": "无健康样本"}

    # load_healthy_paths 返回的是 [(路径, 是否真实), ...]，必须先取出路径。
    # 这里曾经直接把元组当路径传给 imread，导致读图全部失败、数据集为空，
    # 表现为「训练失败」而无任何堆栈——因为失败点在数据加载，不在训练。
    healthy = [p for p, _is_real in healthy]

    rng = np.random.RandomState(C.SEED)
    idx = np.arange(len(healthy))
    rng.shuffle(idx)
    n_train = max(2, int(round(len(healthy) * C.M4_TRAIN_RATIO)))
    n_train = min(n_train, len(healthy) - 1) if len(healthy) > 1 else len(healthy)
    train_paths = [healthy[i] for i in idx[:n_train]]
    eval_paths = [healthy[i] for i in idx[n_train:]]

    # 训练或加载权重。设备在此处统一确定，训练分支与加载分支共用同一个值，
    # 避免「训练在 GPU、加载在 CPU」这种只在特定路径下才暴露的不一致。
    device = "cuda" if _cuda_available() else "cpu"

    model = None
    info = {}
    if not force_retrain:
        model = load_weights(device=device)
        if model is not None and verbose:
            con.ok("已加载既有权重，跳过训练")
            con.muted("若需重新训练，请运行 python run.py --only m4 --retrain", indent=6)

    if model is None:
        if verbose:
            con.info("开始训练自编码器：%d 张健康样本，%d 轮上限"
                     % (len(train_paths), C.M4_EPOCHS))
            con.muted("训练完成后权重会保存，后续运行将直接加载", indent=6)
        t0 = time.time()
        trained, info = train(train_paths, verbose=verbose)
        if trained is None:
            if verbose:
                con.fail("训练失败")
            return {"module": "m4", "ok": False, "reason": "训练失败"}
        model = trained["model"]
        info["train_seconds"] = time.time() - t0
        save_weights(model)

    # 在标定集上算重建误差，定阈值
    train_tensor, _ = load_dataset(train_paths)
    if train_tensor.shape[0] == 0:
        return {"module": "m4", "ok": False, "reason": "标定集为空"}
    import torch
    t_train = torch.from_numpy(train_tensor).to(device)
    train_errs = per_sample_error(model, t_train, device)

    # 阈值取标定集重建误差的 (1 - 目标误报率) 分位：目标 5% 对应 95 分位。
    q = (1.0 - C.M4_TARGET_FAR) * 100.0
    threshold = float(np.percentile(train_errs, q))

    # 在评估集上测误报率
    eval_tensor, eval_sources = load_dataset(eval_paths)
    if eval_tensor.shape[0] == 0:
        return {"module": "m4", "ok": False, "reason": "评估集为空"}
    t_eval = torch.from_numpy(eval_tensor).to(device)
    eval_errs = per_sample_error(model, t_eval, device)

    # 报警口径是 err >= threshold（含等号）；点值误报率与 Wilson 区间一起报。
    n_alarm = int(np.sum(eval_errs >= threshold))
    far = n_alarm / float(len(eval_errs))
    far_ci = metrics.proportion_ci(n_alarm, len(eval_errs))

    out = {
        "module": "m4",
        "ok": True,
        "paradigm": "autoencoder 单类异常检测",
        "device": device,
        "n_train": len(train_paths),
        "n_eval": len(eval_paths),
        "threshold": threshold,
        "target_far": C.M4_TARGET_FAR,
        "false_alarm_rate": far,
        "false_alarm_ci": far_ci,
        "n_alarm": n_alarm,
        "train_error_stats": {
            "mean": float(np.mean(train_errs)),
            "std": float(np.std(train_errs)),
            "min": float(np.min(train_errs)),
            "max": float(np.max(train_errs)),
            "p95": float(np.percentile(train_errs, 95)),
        },
        "eval_error_stats": {
            "mean": float(np.mean(eval_errs)),
            "std": float(np.std(eval_errs)),
            "min": float(np.min(eval_errs)),
            "max": float(np.max(eval_errs)),
            "p95": float(np.percentile(eval_errs, 95)),
        },
        "eval_sources": eval_sources,
        "train_info": info,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "note": ("本模块只学健康样本，报告误报率而不报召回率："
                 "没有真实病鸟照片，任何召回数字都只能来自人造扰动。"),
    }

    if save_result:
        common.write_json(os.path.join(C.OUTPUT_DIR, "m4_result.json"), out)

    if verbose:
        con.ok("模型参数 %s，设备 %s"
               % (common.fmt(out["param_count"]), device))
        con.info("标定集 %d 张训练，评估集 %d 张测试（严格不重叠）"
                 % (len(train_paths), len(eval_paths)))
        con.table(
            ["指标", "数值", "说明"],
            [
                ["阈值", "%.6f" % threshold,
                 "标定集重建误差的 %.0f%% 分位" % q],
                ["标定集误差均值", "%.6f" % out["train_error_stats"]["mean"], ""],
                ["评估集误差均值", "%.6f" % out["eval_error_stats"]["mean"],
                 "与标定集接近说明没有过拟合到训练样本"],
                ["误报率（点值）", common.pct(far),
                 "%d / %d 张被报警" % (n_alarm, len(eval_errs))],
                ["误报率 95% 区间",
                 "{} ~ {}".format(common.pct(far_ci["lo"]), common.pct(far_ci["hi"])),
                 "Wilson 区间"],
            ],
        )
        if n_alarm == 0:
            con.muted("0 次报警不等于误报率为 0，只说明真实误报率很可能低于 %s。"
                      % common.pct(far_ci["hi"]), indent=6)
        con.muted(out["note"])

    return out


def run_parts(force_retrain: bool = False, verbose: bool = True,
              save_result: bool = True, use_m3: bool = True) -> dict:
    """部位级重建：B9 改进方向的具体实现。

    ## 与整体重建的根本区别

    整体重建把整只鸟压成一个标量误差，个体差异（品种、羽色、姿态）与
    真正的异常混在一起，分不开。实测误报率 20.4%，比手工指标的 6.8%
    还差，原因就在这里。

    部位级重建的做法是：按 M3 掩码把鸟裁成眼周、蜡膜、躯干羽毛
    三块，每块单独过自编码器，各自与**自己的**健康基线比较。
    这样「这只鸟羽色浅」只影响它自己的羽毛基线，不会推高眼周的误差。

    ## 判定方式

    三个部位各自有一个健康误差分布（均值 μ、标准差 σ），
    单张图的部位 z = (err - μ) / σ，取三个部位的最大 z 作为该图的异常分。
    这与 M1 取 max-z 的理由完全相同：多重比较下，逐个部位独立判定会把
    误报率抬高到不可用（M1 的 B6 已经踩过这个坑，实测 38%~50%）。

    ## 降级

    M3 权重不存在时，退回主体框 + 几何比例切分，并在结果里标明
    `mask_source`。这种情况下它不比整体重建更有依据，因此如实标注，
    不假装用了掩码。
    """
    if verbose:
        con.section("外观异常判别（部位级重建）")

    healthy, _abnormal = _load_healthy_paths()
    if not healthy:
        if verbose:
            con.warn("没有可用的健康样本")
        return {"module": "m4", "ok": False, "reason": "无健康样本"}

    healthy = [p for p, _is_real in healthy]

    rng = np.random.RandomState(C.SEED)
    idx = np.arange(len(healthy))
    rng.shuffle(idx)
    n_train = max(2, int(round(len(healthy) * C.M4_TRAIN_RATIO)))
    n_train = min(n_train, len(healthy) - 1) if len(healthy) > 1 else len(healthy)
    train_paths = [healthy[i] for i in idx[:n_train]]
    eval_paths = [healthy[i] for i in idx[n_train:]]

    device = "cuda" if _cuda_available() else "cpu"

    # 载入部位级数据。这一步会调 M3 与 M2，比整体重建慢，
    # 但只在训练与评估各走一次。
    if verbose:
        con.info("载入部位级输入（按 M3 掩码切分三个部位）")

    train_tensor, train_sources, train_missing = load_part_dataset(train_paths, use_m3)
    eval_tensor, eval_sources, eval_missing = load_part_dataset(eval_paths, use_m3)

    # 训练或评估任一为空都视为失败，并把来源统计一并返回以便排查。
    if train_tensor.shape[0] == 0 or eval_tensor.shape[0] == 0:
        if verbose:
            con.fail("部位级数据为空，无法训练或评估")
        return {"module": "m4", "ok": False, "reason": "部位级数据为空",
                "train_sources": train_sources, "eval_sources": eval_sources}

    # 待确认：这里只取来源统计的第一个键作为整体 mask_source；
    # 若标定集混有多种来源，该字段只能代表其中一种，本次仅记录不改动。
    mask_source = (list(train_sources.keys())[0] if train_sources else "unknown")
    if verbose:
        con.ok("标定集 %d 张、评估集 %d 张，部位切分来源：%s"
               % (train_tensor.shape[0], eval_tensor.shape[0], mask_source))
        if mask_source != "m3_mask":
            con.warn("M3 掩码不可用，已退回几何比例切分；"
                     "此结果不代表部位级重建的真实效果")

    # 训练：把三个部位合并成一个数据集训练同一个自编码器。
    # 用同一个模型而不是三个独立模型，理由是小样本下每个模型各自只有
    # 十几张训练图，会严重过拟合；共享模型让三个部位互相提供正则。
    # 但误差统计仍然分部位做，这是关键。
    import torch

    n_tr, n_parts = train_tensor.shape[0], train_tensor.shape[1]
    flat_train = train_tensor.reshape((n_tr * n_parts, 3,
                                       C.M4_INPUT_SIZE, C.M4_INPUT_SIZE))

    model = None
    info = {}
    if not force_retrain:
        model = load_weights(device=device)
        if model is not None and verbose:
            con.ok("已加载既有权重，跳过训练")

    if model is None:
        if verbose:
            con.info("开始训练：%d 张图 × %d 部位 = %d 个样本"
                     % (n_tr, n_parts, flat_train.shape[0]))
        t0 = time.time()
        trained, info = train_from_tensor(flat_train, device, verbose=verbose)
        if trained is None:
            if verbose:
                con.fail("训练失败：%s" % info.get("error", "未知原因"))
            return {"module": "m4", "ok": False, "reason": "训练失败"}
        model = trained
        info["train_seconds"] = time.time() - t0
        save_weights(model)

    # 逐部位误差。这里是整个改进的核心：误差不再压成一个标量。
    t_train = torch.from_numpy(train_tensor).to(device)
    t_eval = torch.from_numpy(eval_tensor).to(device)

    train_errs = per_part_error(model, t_train, device)   # [N_train, 3]
    eval_errs = per_part_error(model, t_eval, device)     # [N_eval, 3]

    # 每个部位各自定基线（均值与标准差）
    part_names = ["eye", "cere", "plumage"]
    part_labels = {"eye": "眼周", "cere": "蜡膜", "plumage": "躯干羽毛"}
    baselines = {}
    for p, name in enumerate(part_names):
        vals = train_errs[:, p]
        mu = float(np.mean(vals))
        sd = float(max(np.std(vals), 1e-8))
        baselines[name] = {"mean": mu, "std": sd,
                           "p95": float(np.percentile(vals, 95))}

    # 把误差换算成 z 分数，取三个部位的最大 z 作为该图的异常分
    z_all_train = np.zeros_like(train_errs)
    z_all_eval = np.zeros_like(eval_errs)
    for p, name in enumerate(part_names):
        b = baselines[name]
        z_all_train[:, p] = (train_errs[:, p] - b["mean"]) / b["std"]
        z_all_eval[:, p] = (eval_errs[:, p] - b["mean"]) / b["std"]

    maxz_train = z_all_train.max(axis=1)
    maxz_eval = z_all_eval.max(axis=1)

    # 阈值与 M1 同口径：标定集 max-z 的 95 分位
    target_far = C.M4_TARGET_FAR
    q = (1.0 - target_far) * 100.0
    threshold = float(np.percentile(maxz_train, q))

    n_alarm = int(np.sum(maxz_eval >= threshold))
    far = n_alarm / float(len(maxz_eval))
    far_ci = metrics.proportion_ci(n_alarm, len(maxz_eval))

    # 哪个部位最容易误报，是后续改进的具体依据
    per_part_far = {}
    for p, name in enumerate(part_names):
        n_a = int(np.sum(z_all_eval[:, p] >= threshold))
        per_part_far[name] = {
            "label": part_labels[name],
            "n_alarm": n_a,
            "far": n_a / float(len(z_all_eval)),
            "baseline_mean": baselines[name]["mean"],
            "baseline_std": baselines[name]["std"],
        }

    out = {
        "module": "m4",
        "ok": True,
        "mode": "部位级重建（B9 改进）",
        "paradigm": "autoencoder 单类异常检测 + 部位级误差",
        "mask_source": mask_source,
        "device": device,
        "n_train": len(train_paths),
        "n_eval": len(eval_paths),
        "threshold": threshold,
        "target_far": target_far,
        "false_alarm_rate": far,
        "false_alarm_ci": far_ci,
        "n_alarm": n_alarm,
        "part_baselines": baselines,
        "per_part_far": per_part_far,
        "active_parts": list(part_names),
        "n_active_parts": len(part_names),
        "maxz_stats": {
            "median": float(np.median(maxz_eval)),
            "p95": float(np.percentile(maxz_eval, 95)),
            "max": float(np.max(maxz_eval)),
        },
        "missing_parts_train": train_missing,
        "missing_parts_eval": eval_missing,
        "train_sources": train_sources,
        "eval_sources": eval_sources,
        "train_info": info,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "note": ("部位级重建把误差按眼周、蜡膜、躯干羽毛分开统计，"
                 "每个部位与自己的健康基线比较，以吸收个体差异。"
                 "判定取三个部位的最大 z，避免多重比较抬高误报率。"
                 "仍只报误报率，不报召回率。"),
    }

    if save_result:
        common.write_json(os.path.join(C.OUTPUT_DIR, "m4_result.json"), out)

    if verbose:
        con.table(
            ["指标", "数值", "说明"],
            [
                ["部位切分来源", mask_source,
                 "m3_mask 为真实掩码，其余为几何近似"],
                ["阈值", "%.3f" % threshold,
                 "标定集 max-z 的 %.0f%% 分位" % q],
                ["**误报率（点值）**", common.pct(far),
                 "%d / %d 张被报警" % (n_alarm, len(maxz_eval))],
                ["误报率 95% 区间",
                 "{} ~ {}".format(common.pct(far_ci["lo"]), common.pct(far_ci["hi"])),
                 "Wilson 区间"],
                ["max-z 中位", common.fmt(out["maxz_stats"]["median"], 2), ""],
            ],
        )
        con.section("各部位的误报贡献")
        con.table(
            ["部位", "误报率", "误报数", "健康基线均值"],
            [[per_part_far[n]["label"],
              common.pct(per_part_far[n]["far"]),
              "%d" % per_part_far[n]["n_alarm"],
              common.fmt(per_part_far[n]["baseline_mean"], 5)]
             for n in part_names],
        )
        con.muted(out["note"])

    return out


def train_from_tensor(flat_tensor, device, verbose: bool = True, epochs: int = None):
    """在已展平的部位样本上训练自编码器。

    与 train() 的区别是输入已经准备好（没有读盘与裁切），
    因为它被 run_parts 用，那里已经把三个部位都切好了。

    epochs 默认取 C.M4_PART_EPOCHS 而不是 C.M4_EPOCHS。这个区分至关重要：
    实测部位级重建对轮次很敏感：200 轮时误报率 89.8%，当前正式设置 10 轮时
    为 4/49 = 8.2%（见 outputs/m4_result.json 与 README B14）。
    两者绝不能共用同一个轮数。
    """
    import torch
    import torch.nn as nn

    epochs = C.M4_PART_EPOCHS if epochs is None else epochs

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)

    n = flat_tensor.shape[0]
    if n == 0:
        return None, {"error": "空数据集"}

    model = _build_model().to(device)
    # flat_tensor 可能是 numpy 也可能是 torch 张量，两种都要能接。
    # 之前写成 flat_tensor.to(device)，numpy 数组没有 .to 方法，直接崩。
    if isinstance(flat_tensor, torch.Tensor):
        tensor = flat_tensor.to(device)
    else:
        tensor = torch.from_numpy(flat_tensor).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=C.M4_LR)
    criterion = nn.MSELoss()

    history = []
    best_state = None
    best_score = -1e9
    batch = min(C.M4_BATCH, n)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, batch):
            sel = perm[i:i + batch]
            x = tensor[sel]
            recon = model(x)
            loss = criterion(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * sel.shape[0]
        avg = total / n
        history.append(avg)

        if ep % 5 == 0 or ep == epochs:
            # 同 train()：按训练集自身重建误差的分散度挑模型，越接近 0.35 分越高。
            model.eval()
            with torch.no_grad():
                errs = per_sample_error(model, tensor, device)
            spread = float(np.std(errs) / (np.mean(errs) + 1e-8))
            score = -abs(spread - 0.35)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            if verbose:
                con.muted("轮次 %2d  损失 %.6f  分散度 %.3f" % (ep, avg, spread))

        if ep > 20 and len(history) > 15:
            recent = history[-15:]
            if max(recent) - min(recent) < max(1e-6, min(recent) * 1e-3):
                if verbose:
                    con.muted("第 %d 轮早停" % ep)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    return model, {
        "n_train": int(n),
        "epochs_run": len(history),
        "final_loss": float(history[-1]) if history else 0.0,
        "device": str(device),
        "param_count": int(sum(p.numel() for p in model.parameters())),
    }


def _cuda_available() -> bool:
    """返回当前环境是否可用 CUDA；torch 不可导入或无 GPU 时返回 False。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _load_healthy_paths():
    """从 manifest 载入健康样本路径，复用 M1 的口径。"""
    from modules import m1_classic_cv as m1
    return m1.load_healthy_paths()


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M4 外观异常判别 · 单独运行")
    run()
