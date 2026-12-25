# -*- coding: utf-8 -*-
"""控制台输出工具。

设计原则只有一条：教师机上的终端可能不支持颜色，也可能被重定向到文件。
因此这里不依赖 ANSI 颜色，只用文字标记区分层级，保证任何终端下都读得懂。
表格要对齐中文，所以自己算显示宽度，而不是用 len()。
"""

from __future__ import annotations

import sys
import unicodedata

# ---------------------------------------------------------------- 编码


def setup_stdio() -> None:
    """把标准输出切到 UTF-8。

    Windows 控制台在多数情况下本身就是 UTF-8，重定向到文件时则可能变成
    GBK，中文会直接抛 UnicodeEncodeError。errors="replace" 是兜底，
    宁可出现一个替换符，也不要让整个程序因为打印而崩掉。
    """
    # stderr 也要设置：异常堆栈里的中文同样可能触发编码错误
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


# ---------------------------------------------------------------- 宽度


def _char_width(ch: str) -> int:
    """单个字符的显示宽度。东亚宽字符与全角字符占两列。"""
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def disp_width(text: str) -> int:
    """字符串在等宽终端里占的列数。"""
    return sum(_char_width(c) for c in str(text))


def pad(text: str, width: int, align: str = "left") -> str:
    """按显示宽度补齐，中英文混排也能对齐。"""
    text = str(text)
    gap = max(0, width - disp_width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        # 余数为奇数时把多出的一个空格放到右侧，补出的总宽度仍恰好为 width
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


# ---------------------------------------------------------------- 基本输出


def title(text: str) -> None:
    """打印带上下分隔线的一级标题，分隔线固定为 64 个等号。"""
    line = "=" * 64
    print()
    print(line)
    print(text)
    print(line)


def section(text: str) -> None:
    """打印二级分节标题；横线长度取 max(0, 60 - 标题显示宽度)。"""
    print()
    print("-- %s %s" % (text, "-" * max(0, 60 - disp_width(text))))


def ok(text: str) -> None:
    """以「[通过]」前缀打印一行成功状态。"""
    print("  [通过] %s" % text)


def fail(text: str) -> None:
    """以「[失败]」前缀打印一行失败状态。"""
    print("  [失败] %s" % text)


def warn(text: str) -> None:
    """以「[注意]」前缀打印一行警告。"""
    print("  [注意] %s" % text)


def pending(text: str) -> None:
    """以「[待建]」前缀打印一行尚未实现的状态。"""
    print("  [待建] %s" % text)


def info(text: str) -> None:
    """打印一条普通信息行，不带状态前缀。"""
    print("  %s" % text)


def muted(text: str, indent: int = 6) -> None:
    """以若干空格缩进打印次要说明，默认缩进 6 个空格。"""
    print("%s%s" % (" " * indent, text))


def kv(key: str, value, width: int = 22) -> None:
    """按显示宽度把键补齐到 width 列后打印键值对，默认键宽 22 列。"""
    print("  %s %s" % (pad(key, width), value))


# ---------------------------------------------------------------- 表格


def table(headers, rows, aligns=None) -> None:
    """打印等宽表格。

    列宽按该列最长单元格计算，中文按两列计。aligns 可指定每列对齐方式，
    默认第一列左对齐、其余右对齐——指标表里数字右对齐更好读。
    """
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in row] for row in rows]
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)

    widths = []
    for i, h in enumerate(headers):
        w = disp_width(h)
        for row in rows:
            if i < len(row):
                w = max(w, disp_width(row[i]))
        widths.append(w)

    sep = "  "
    print("  " + sep.join(pad(h, widths[i]) for i, h in enumerate(headers)))
    print("  " + sep.join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        cells = []
        for i in range(len(headers)):
            # 某行单元格数不足表头时按空串补齐，避免索引越界
            cell = row[i] if i < len(row) else ""
            cells.append(pad(cell, widths[i], aligns[i] if i < len(aligns) else "left"))
        print("  " + sep.join(cells))


def bullet(items, indent: int = 2) -> None:
    """打印若干条要点。"""
    for it in items:
        print("%s- %s" % (" " * indent, it))
