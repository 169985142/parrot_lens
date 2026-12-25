# -*- coding: utf-8 -*-
"""图像读写。

单独封装的主要原因是中文路径：cv2.imread 在 Windows 上遇到含中文的路径
会直接返回 None，且不抛异常。本项目所有数据都放在「智能图像处理」「期末考核」
这类含中文的目录下，若直接用 cv2.imread，会得到「读图失败」但查不出原因。
因此统一改为 np.fromfile + cv2.imdecode 这条通路。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

# 允许的图片扩展名（小写）。网页层 config.WEB_ALLOWED_EXTS 单独列了一份
# 同口径白名单；新增或删除格式时两处必须同步。
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def ensure_dir(path: str) -> str:
    """确保目录存在并返回它。"""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def imread(path: str, flags: int = cv2.IMREAD_COLOR):
    """按给定的 OpenCV flags 读图，支持中文路径。

    读失败返回 None，由调用方决定如何处理；这里不抛异常，是为了让
    批量处理时单张坏图不至于中断整轮。
    """
    try:
        # 走 np.fromfile + imdecode 的中文路径兼容通路（原因见模块 docstring）
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            # 空文件无法解码，直接按读取失败处理
            return None
        img = cv2.imdecode(buf, flags)
        return img
    except Exception:
        return None


def imwrite(path: str, img, quality: int = 95) -> bool:
    """写图，支持中文路径。"""
    if img is None:
        return False
    try:
        ensure_dir(os.path.dirname(os.path.abspath(path)))
        ext = os.path.splitext(path)[1].lower() or ".png"
        # 无扩展名时按 PNG 编码：cv2.imencode 需要扩展名来决定编码器
        params = []
        if ext in (".jpg", ".jpeg"):
            # JPEG 质量参数取 0~100，默认 95；该参数只对有损的 JPEG 生效
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        elif ext == ".png":
            # PNG 压缩级别取 0~9，这里固定为 6：越高文件越小、写入越慢
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
        ok, buf = cv2.imencode(ext, img, params)
        if not ok:
            return False
        # 用 tofile 写字节，避免 cv2.imwrite 在 Windows 中文路径下静默失败
        buf.tofile(path)
        return True
    except Exception:
        return False


def list_images(directory: str) -> list:
    """递归列出目录下所有图片，结果按路径排序以保证可复现。"""
    found = []
    if not os.path.isdir(directory):
        return found
    for base, _dirs, files in os.walk(directory):
        for name in files:
            # 扩展名统一转小写再比对，兼容 .JPG / .PNG 等大写后缀
            if name.lower().endswith(IMAGE_EXTS):
                found.append(os.path.join(base, name))
    found.sort()
    return found


def resize_max_side(img, max_side: int):
    """等比缩小到长边不超过 max_side；不放大，避免引入插值伪影。"""
    if img is None:
        return None
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    # 等比缩小系数；INTER_AREA 更适合缩小采样，可减少摩尔纹
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # round 后至少保留 1 像素，防止极端长条图被压成 0 宽或 0 高
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def to_relative(path: str, base: str) -> str:
    """转成相对路径并统一使用正斜杠，便于跨平台比对。"""
    try:
        rel = os.path.relpath(path, base)
    except ValueError:
        # Windows 下跨盘符时 relpath 会抛 ValueError，此时退回原路径
        rel = path
    return rel.replace("\\", "/")
