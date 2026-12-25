# -*- coding: utf-8 -*-
"""通用小工具：JSON 读写、目录准备、稳定哈希。

JSON 读写集中在此，是为了统一编码与缩进。若各模块各自 json.dump，
很容易出现某处写成 GBK 或没有 ensure_ascii=False，导致中文变乱码。
"""

from __future__ import annotations

import hashlib
import json
import os


def ensure_dirs(*paths) -> None:
    """确保给定目录都存在，已存在时不报错；空字符串或 None 会被跳过。"""
    for p in paths:
        if p:
            # 空值可能来自「可选输出目录」这类配置，跳过即可，不能把 "" 当成当前目录
            os.makedirs(p, exist_ok=True)


def read_json(path: str, default=None):
    """读 JSON。文件不存在或损坏时返回 default，不抛异常。"""
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def write_json(path: str, data) -> bool:
    """写 JSON，始终 UTF-8、缩进 2、保留中文。"""
    try:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def write_text(path: str, text: str) -> bool:
    """把文本按 UTF-8 覆盖写入文件，自动创建父目录；失败返回 False。

    换行固定写成 LF（newline="\\n"），避免同一份文本因运行平台不同而
    出现 CRLF/LF 差异，影响字节级复核。
    """
    try:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        # 以覆盖方式写入：同名文件会被本次内容整体替换，不做追加或合并
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return True
    except Exception:
        return False


def stable_hash(text: str, length: int = 12) -> str:
    """稳定哈希。用 sha256 而不是内置 hash()，因为后者每次进程重启都变。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def fmt(value, digits: int = 4) -> str:
    """数值格式化。非数值或 NaN 统一显示为 --，避免表格里出现 nan。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "--"
    if v != v:  # NaN
        return "--"
    if v == int(v) and abs(v) < 1e9:
        return str(int(v))
    return ("%." + str(digits) + "f") % v


def pct(value, digits: int = 1) -> str:
    """把 0~1 的比例格式化为百分数。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "--"
    if v != v:
        return "--"
    return ("%." + str(digits) + "f%%") % (v * 100.0)
