# -*- coding: utf-8 -*-
"""M6 双通道证据融合。

## 这个模块解决什么问题

前五个模块各自给出一个「异常程度」，但用户要的不是五个分数，而是
「健康 / 建议观察 / 建议就医」三档结论。M6 就是把多路证据收敛成一个判断，
并且**每个判断都能倒查是哪一路、哪个部位、哪个指标触发的**。

## 为什么用规则层而不是端到端网络

1. **没有标签**。要训融合层，需要「哪些鸟健康、哪些该就医」的真实结果，
   项目一张病鸟照片都没有。用自造标签训出来的融合层，学的是人造扰动的规律，
   不是真实判断。
2. **可解释性**。规则层的每条判定都能写成一句人话：「眼周红度超出健康
   95% 分位，且粪便形态明显偏离，因此建议就医」。神经网络给出的是权重，
   无法在答辩时指着说清为什么。
3. **可调**。医生或用户对某一路证据的信任程度不同，规则层改一行就行。

这条取舍写进报告，答辩时要能解释「为什么不上模型」。

## 三档判定的依据

证据按「是否越界」和「越界多远」分三档。合并规则：

| 体态通道 | 粪便通道 | 结论 | 理由 |
| --- | --- | --- | --- |
| 正常 | 正常 | 健康 | 两路都未见异常 |
| 轻度偏离 | 正常/轻度 | 建议观察 | 单路轻度偏离，可能是拍摄或个体差异 |
| 明显偏离 | 任意 | 建议就医 | 单路强偏离已足够值得就医 |
| 任意 | 明显偏离 | 建议就医 | 粪便形态明显偏离是重要信号 |
| 轻度偏离 | 轻度偏离 | 建议就医 | 两路同时偏离，交叉印证 |

**关键设计**：两路都正常才给「健康」。缺一路时不硬给健康：若已知的那一路
已达「明显偏离」，仍判「建议就医」并列出缺失通道；否则降级为「建议观察」
并说明缺哪一路。两路都缺时由上层（web/pipeline.py）直接拒绝判定，不把
缺证据当作正常——这与 M1 的 V11「定位失败拒绝判定」是同一条原则。

## 与 M5 的关系

M5 只输出形态偏离程度，不输出病名。M6 拿到的是那个偏离分，
因此 M6 的判定里**不会出现任何病名**，只会说「粪便形态偏离程度较高」。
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
from utils import common, console as con


# ---------------------------------------------------------------- 证据收集


def load_stage_evidence() -> dict:
    """从 outputs/ 读取 M1、M4、M5 的结果，整理成融合所需的证据。

    模块之间通过 JSON 解耦，这是既定设计：任何一个模块单独重跑，
    融合都能重新读取，不需要按顺序重算前面的。

    缺失某个模块时如实记录，不编造。这一点与 M5「无数据不伪造」同一条纪律：
    融合层如果给缺失的通道补一个默认值，最终结论就建立在假数据上。
    """
    # 证据结构固定：posture / dropping 各带 available 与 source，missing 记录缺失通道。
    ev = {
        "posture": {"available": False, "source": []},
        "dropping": {"available": False, "source": []},
        "missing": [],
    }

    # 体态通道：M1 与 M4 是并列的两路，任一可用即可
    m1 = common.read_json(os.path.join(C.OUTPUT_DIR, "m1_result.json"), default=None)
    m4 = common.read_json(os.path.join(C.OUTPUT_DIR, "m4_result.json"), default=None)

    # 只摘取融合需要的标量（阈值、误报率、maxz 统计），不复制整份上游结果。
    posture_parts = []
    if m1 and m1.get("ok"):
        ev["posture"]["m1"] = {
            "far": m1.get("false_alarm_rate", 0.0),
            "threshold": m1.get("threshold_used", 0.0),
            "n_eval": m1.get("n_eval", 0),
            "maxz_max": (m1.get("maxz_stats") or {}).get("max", 0.0),
            "maxz_median": (m1.get("maxz_stats") or {}).get("median", 0.0),
        }
        posture_parts.append("m1")
        ev["posture"]["source"].append("M1 传统视觉指标")

    if m4 and m4.get("ok"):
        ev["posture"]["m4"] = {
            "far": m4.get("false_alarm_rate", 0.0),
            "threshold": m4.get("threshold", 0.0),
            "n_eval": m4.get("n_eval", 0),
            "maxz_median": (m4.get("maxz_stats") or {}).get("median", 0.0),
            "maxz_max": (m4.get("maxz_stats") or {}).get("max", 0.0),
            "mode": m4.get("mode", "整体重建"),
        }
        posture_parts.append("m4")
        ev["posture"]["source"].append("M4 外观异常判别")

    # 至少一路体态证据可用即认为体态通道可用。
    ev["posture"]["available"] = bool(posture_parts)

    # 粪便通道：M5
    # M5 结果里取分类准确率与偏离阈值；classification 缺失时 accuracy 为 None。
    m5 = common.read_json(os.path.join(C.OUTPUT_DIR, "m5_result.json"), default=None)
    if m5 and m5.get("ok") and m5.get("status", "ready") == "ready":
        ev["dropping"]["m5"] = {
            "accuracy": (m5.get("classification") or {}).get("accuracy"),
            "n_poultry": m5.get("n_poultry", 0),
            "n_parrot": m5.get("n_parrot", 0),
            "deviation_thresholds": m5.get("deviation_thresholds", {}),
        }
        ev["dropping"]["available"] = True
        ev["dropping"]["source"].append("M5 粪便形态判别")

    # 未可用的通道名汇总到 missing，供上层或报告显示。
    for key, name in (("posture", "体态通道"), ("dropping", "粪便通道")):
        if not ev[key]["available"]:
            ev["missing"].append(name)

    return ev


# ---------------------------------------------------------------- 判定规则


def level_from_ratio(ratio: float, mild: float, strong: float) -> tuple:
    """把一个「相对程度」换算成三档，返回 (档位, 说明)。

    ratio 的含义：相对阈值的倍数。1.0 表示刚好达到阈值。
    这样定义的好处是不同通道的量纲不同也能比较——M1 的 z 值、M4 的重建误差、
    M5 的概率，都能先归一化成「距阈值多远」再统一判定。
    """
    # 边界约定：ratio == mild 归入 mild，ratio == strong 归入 strong（严格小于才降档）。
    if ratio < mild:
        return "normal", "未见明显偏离"
    if ratio < strong:
        return "mild", "轻度偏离"
    return "strong", "明显偏离"


def judge(posture_level: str, dropping_level: str) -> dict:
    """按证据表给出三档结论。

    规则就是模块开头那张表，这里逐条落实。写成显式的判断而不是查找表，
    是为了让每条规则旁边能写清理由，答辩时可以直接指着代码讲。
    """
    # 每条规则返回统一结构：verdict 为中文档位、code 为机器可读代码、reason 为说明、
    # rule 为规则编号；后面 fuse_one 会在这个结构上追加证据与缺失信息。
    # 1) 两路都正常 → 健康
    if posture_level == "normal" and dropping_level == "normal":
        return {
            "verdict": "健康",
            "code": "healthy",
            "reason": "体态与粪便两路证据均未见明显偏离。",
            "rule": "R1：两路均正常",
        }

    # 2) 任一路明显偏离 → 建议就医
    # 强偏离优先于「两路同时轻度偏离」：先判 R2/R3，再判 R4。
    if posture_level == "strong":
        return {
            "verdict": "建议就医",
            "code": "vet",
            "reason": "体态通道出现明显偏离，单路强度已足以建议就医。",
            "rule": "R2：体态通道明显偏离",
        }
    if dropping_level == "strong":
        return {
            "verdict": "建议就医",
            "code": "vet",
            "reason": "粪便形态明显偏离，这是需要留意的重要信号。",
            "rule": "R3：粪便通道明显偏离",
        }

    # 3) 两路同时轻度偏离 → 建议就医（交叉印证）
    # R4 必须放在单路轻度之前判断，否则会被最后的 R5 吞掉。
    if posture_level == "mild" and dropping_level == "mild":
        return {
            "verdict": "建议就医",
            "code": "vet",
            "reason": "体态与粪便两路同时轻度偏离，交叉印证下值得就医复核。",
            "rule": "R4：两路同时轻度偏离",
        }

    # 4) 单路轻度偏离 → 建议观察
    # 走到这里说明两路都在 normal/mild 内且至少一路为 mild，按 R5 处理；
    # judge 的调用方负责把 unknown 占位成 normal，本函数不处理未知档位。
    return {
        "verdict": "建议观察",
        "code": "watch",
        "reason": "单路出现轻度偏离，可能来自拍摄条件或个体差异，建议继续观察。",
        "rule": "R5：单路轻度偏离",
    }


def fuse_one(posture_ratio: float = None, dropping_ratio: float = None,
             mild: float = 1.0, strong: float = 1.6) -> dict:
    """对单次输入做融合判定。

    参数用「相对阈值的倍数」，缺一路时传 None。
    缺一路时不硬给健康：若已知的那一路明显偏离，仍判「建议就医」并列出
    缺失通道；否则降级为「建议观察」并说明缺哪一路。两路都缺时上层直接
    拒绝判定；本函数单独收到两路 None 时仍按 R0 返回建议观察，不会判健康。
    没有证据时不能当作「没有异常」，这与 M1 的 V11「定位失败拒绝判定」是同一条原则。
    """
    evid = []

    # ratio 为 None 表示该路证据缺失，档位记 unknown，并在证据说明中写明。
    if posture_ratio is None:
        p_level = "unknown"
        evid.append("体态通道证据缺失")
    else:
        p_level, p_txt = level_from_ratio(posture_ratio, mild, strong)
        evid.append("体态通道：%s（距阈值 %.2f 倍）" % (p_txt, posture_ratio))

    if dropping_ratio is None:
        d_level = "unknown"
        evid.append("粪便通道证据缺失")
    else:
        d_level, d_txt = level_from_ratio(dropping_ratio, mild, strong)
        evid.append("粪便通道：%s（距阈值 %.2f 倍）" % (d_txt, dropping_ratio))

    # 有通道缺失时不能判健康，这是硬约束
    # 先用 normal 占位缺失通道得到基准判定：已知通道若已足以判就医则保留，
    # 否则一律降级为建议观察（R0）。
    if "unknown" in (p_level, d_level):
        missing = []
        if p_level == "unknown":
            missing.append("体态")
        if d_level == "unknown":
            missing.append("粪便")
        base = judge(p_level if p_level != "unknown" else "normal",
                     d_level if d_level != "unknown" else "normal")
        # 若已知的那一路就是明显的，结论不变；否则降级
        # 已知通道触发 R2/R3 时保留就医结论，同时仍列出缺失通道。
        if base["code"] == "vet":
            return {"verdict": base["verdict"], "code": base["code"],
                    "reason": base["reason"], "rule": base["rule"],
                    "evidence": evid,
                    "missing_channels": missing,
                    "degraded": False}
        return {
            "verdict": "建议观察",
            "code": "watch",
            "reason": "缺少%s通道证据，无法给出健康结论。请补充拍摄后重新判定。"
                      % "与".join(missing),
            "rule": "R0：证据不全，拒绝判定为健康",
            "evidence": evid,
            "missing_channels": missing,
            "degraded": True,
        }

    # 两路证据齐全时直接按规则表判定，并补上证据与档位字段。
    base = judge(p_level, d_level)
    base["evidence"] = evid
    base["missing_channels"] = []
    base["degraded"] = False
    base["posture_level"] = p_level
    base["dropping_level"] = d_level
    return base


# ---------------------------------------------------------------- 主流程


def run(verbose: bool = True, save_result: bool = True) -> dict:
    """跑融合：收集证据 → 演示三类典型情形 → 落盘。

    ## 为什么这里不做「批量评估准确率」

    融合层要报准确率，必须有「正确的最终结论」作为标签。项目没有：
    97 张鹦鹉全是健康态，没有病鸟照片，也就没有「应该判就医」的样本。

    因此本模块**不报融合准确率**，只做两件事：
      1. 验证规则层在各类证据组合下的行为符合设计（单元式自检）；
      2. 给出真实数据的通道状态与建议的判定路径。

    这与全项目「只报误报率、不报召回率」的诚实口径一致。
    在报告里要写清：融合层是规则，不是学习得到的分类器，
    它的正确性通过规则审查与边界用例验证，而不是通过测试集准确率。
    """
    if verbose:
        con.section("双通道证据融合")

    # 读不到任何上游结果时，ev 中两路的 available 都为 False。
    ev = load_stage_evidence()

    if verbose:
        if ev["posture"]["available"]:
            con.ok("体态通道证据：%s" % "、".join(ev["posture"]["source"]))
        else:
            con.warn("体态通道证据缺失（M1 与 M4 的结果都没有）")
        if ev["dropping"]["available"]:
            con.ok("粪便通道证据：%s" % "、".join(ev["dropping"]["source"]))
        else:
            con.warn("粪便通道证据缺失（M5 结果不存在）")

    # 规则层自检：覆盖全部组合，确认每条规则都能被触发
    # 每个用例给出体态与粪便两路的 ratio；None 表示该路证据缺失；
    # 0.5 / 1.2 / 2.0 分别落在默认 mild=1.0、strong=1.6 三档内。
    cases = [
        ("两路正常", 0.5, 0.5),
        ("体态轻度", 1.2, 0.5),
        ("粪便轻度", 0.5, 1.2),
        ("两路轻度", 1.2, 1.2),
        ("体态明显", 2.0, 0.5),
        ("粪便明显", 0.5, 2.0),
        ("两路明显", 2.0, 2.0),
        ("缺体态", None, 0.5),
        ("缺粪便", 0.5, None),
    ]

    table_rows = []
    checks = []
    # 每个用例执行一次 fuse_one，记录判定、命中规则与是否降级。
    for name, p, d in cases:
        r = fuse_one(p, d)
        table_rows.append([name, r["verdict"], r["rule"]])
        checks.append({"case": name, "posture_ratio": p, "dropping_ratio": d,
                       "verdict": r["verdict"], "rule": r["rule"],
                       "degraded": r["degraded"]})

    # 一致性断言：捕捉规则表被改坏的情况
    problems = []
    # expect 是规则表的基线期望，仅用于自检断言，不参与真实数据判定。
    expect = {
        "两路正常": "健康",
        "体态轻度": "建议观察",
        "粪便轻度": "建议观察",
        "两路轻度": "建议就医",
        "体态明显": "建议就医",
        "粪便明显": "建议就医",
        "两路明显": "建议就医",
        "缺体态": "建议观察",
        "缺粪便": "建议观察",
    }
    for row in checks:
        exp = expect.get(row["case"])
        if exp and row["verdict"] != exp:
            problems.append("%s：期望 %s，实际 %s" % (row["case"], exp, row["verdict"]))

    # 真实数据的通道状态
    # live 只做参考比值，不把最大偏离直接换算成三档判定。
    live = {}
    m1 = ev["posture"].get("m1")
    m4 = ev["posture"].get("m4")
    if m1:
        # M1 的 maxz_max 与阈值之比，即「最偏离的那张距阈值多远」
        thr = m1.get("threshold") or 1e-9
        live["m1_max_ratio"] = float(m1.get("maxz_max", 0.0)) / float(thr)
    if m4:
        thr4 = m4.get("threshold") or 1e-9
        live["m4_max_ratio"] = float(m4.get("maxz_max", 0.0)) / float(thr4)

    # 对外结果结构：
    #   evidence 是两路证据摘要与缺失列表；
    #   rule_checks / rule_problems / n_rules_ok 是规则自检结果；
    #   live_evidence_ratio 是真实数据距阈值的倍数；
    #   verdict_levels 固定列出三档中文档位。
    out = {
        "module": "m6",
        "ok": not problems,
        "stage": "rule_based_fusion",
        "evidence": ev,
        "rule_checks": checks,
        "rule_problems": problems,
        "n_rules_ok": len(checks) - len(problems),
        "n_rules_total": len(checks),
        "live_evidence_ratio": live,
        "verdict_levels": ["健康", "建议观察", "建议就医"],
        "note": ("融合层是可解释规则，不是机器学习模型。"
                 "本模块不报融合准确率，因为项目没有「正确结论」标签："
                 "97 张鹦鹉全为健康态，无病鸟样本可用于验证就医判定。"
                 "规则的正确性通过规则审查与边界用例自检保证，"
                 "而不是通过测试集准确率。"
                 "粪便通道只提供形态偏离程度，因此判定中不含任何病名。"),
    }

    if save_result:
        if not common.write_json(os.path.join(C.OUTPUT_DIR, "m6_result.json"), out):
            con.fail("M6 结果文件写入失败：outputs/m6_result.json")
            out["ok"] = False
            if "reason" not in out:
                out["reason"] = "m6_result.json 写入失败"

    if verbose:
        con.info("规则层自检：%d / %d 通过" % (out["n_rules_ok"], out["n_rules_total"]))
        con.table(["证据组合", "判定", "命中规则"], table_rows,
                  aligns=["left", "left", "left"])
        if problems:
            # con.fail 只打印，不抛异常，自检失败仍会继续返回结果。
            con.fail("规则自检发现问题：")
            for p in problems:
                con.muted(p, indent=6)
        if live:
            con.section("真实数据距阈值的倍数")
            for k, v in live.items():
                con.info("%s：%.2f 倍阈值" % (k, v))
        con.muted(out["note"])

    return out


if __name__ == "__main__":
    con.setup_stdio()
    con.title("M6 双通道证据融合 · 单独运行")
    run()
