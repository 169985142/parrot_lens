# -*- coding: utf-8 -*-
"""ParrotLens 统一入口。

行为设计围绕三条约束：

1) 快。阶段一的两个模块只依赖 OpenCV，十几秒就能跑完。后续模块会加载权重
   走「加载 → 评估 → 出结果」的通路，不做现场训练；只有权重缺失时才提示
   需要训练，并说清预计耗时，让运行者自己决定是否训练。

2) 不中断。每个模块各自 try/except 包裹，任何一个失败只标记该模块失败并
   继续跑后面的。理由：模块之间解耦，一个错误不该让其他的结果也不可见。

3) 可核对。终端输出与 outputs/summary.md 内容一一对应，事后能凭文件复查，
   不依赖终端滚动缓冲。

用法：
    python run.py              # 完整流程（完整跑完所有模块）
    python run.py --only m0,m1 # 只跑指定模块
    python run.py --build-data # 先重建数据索引再跑
    python run.py --no-vis     # 不输出可视化图，只出数字
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
# 把脚本所在目录加入 sys.path，保证从任意工作目录执行 python run.py 时
# 都能导入同目录下的 config、modules 与 web 包
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import config as C
from utils import common, console as con


# ---------------------------------------------------------------- 环境自检


def data_needs_rebuild() -> tuple:
    """判断数据索引是否需要重建，返回 (是否需要, 原因)。

    只检查「索引是否存在」是不够的。实际会遇到两种情况：索引在但图片被删了、
    或者索引记录的路径与磁盘上的实际位置对不上。因此启动前检查记录对应文件
    是否真实存在：索引缺失、为空或全部记录缺失时重建；仅部分缺失时保留索引，
    由主流程提示并跳过缺失项，不因为图片缺失而反复重建索引。
    """
    if not os.path.exists(C.MANIFEST):
        return True, "数据索引不存在"

    manifest = common.read_json(C.MANIFEST, default=None)
    if not manifest or not manifest.get("records"):
        return True, "数据索引为空"

    records = manifest["records"]
    # 全量检查在两千条记录时也只要几十毫秒，比抽样更可靠
    missing = 0
    for rec in records:
        # 记录里的 path 是相对项目根的路径，必须拼上 C.ROOT 再检查实际文件
        if not os.path.exists(os.path.join(C.ROOT, rec.get("path", ""))):
            missing += 1

    if missing == len(records):
        return True, "索引中的图片全部缺失"
    if missing > max(5, int(len(records) * 0.2)):
        # 缺失超过 max(5, 记录数 20%) 时保留索引并提示跳过缺失项；只有全部缺失才重建。
        return False, "有 %d/%d 张图片缺失，将跳过缺失项继续运行" % (missing, len(records))
    return False, ""


def check_env() -> dict:
    """运行前自检：依赖、数据、权重、设备。

    若有缺失，直接指出缺哪个包。
    """
    status = {
        "missing_pkgs": [],
        "data_state": "missing",
        "n_records": 0,
        "synthetic_only": False,
        "device": "cpu",
        "gpu": None,
        "python": sys.version.split()[0],
    }

    for mod, pkg in (("numpy", "numpy"), ("cv2", "opencv-python")):
        try:
            __import__(mod)
        except ImportError:
            status["missing_pkgs"].append(pkg)

    manifest = common.read_json(C.MANIFEST, default=None)
    if manifest and manifest.get("records"):
        status["data_state"] = "ready"
        status["n_records"] = manifest.get("n_records", len(manifest["records"]))
        status["synthetic_only"] = bool(manifest.get("synthetic_only", False))

    try:
        import torch
        if torch.cuda.is_available():
            status["device"] = "cuda"
            status["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        # torch 在阶段一并非必需，缺失不算错误
        pass

    return status


def print_env(st: dict) -> None:
    """把环境自检结果打印成终端可读的几行信息。"""
    con.title("ParrotLens 环境自检")

    if st["missing_pkgs"]:
        con.fail("缺少依赖：%s" % ", ".join(st["missing_pkgs"]))
        con.muted("请在 PowerShell 中执行：")
        con.muted("  pip install %s" % " ".join(st["missing_pkgs"]), indent=4)
    else:
        con.ok("依赖齐全：numpy / opencv")

    if st["data_state"] == "ready":
        # 仅合成数据时在终端明确标出，避免把管线连通性验证当成真实性能
        note = "（仅受控合成数据）" if st["synthetic_only"] else ""
        con.ok("数据索引就绪：%d 条记录%s" % (st["n_records"], note))
    else:
        con.warn("数据索引缺失，将先自动构建")

    kv = []
    kv.append(("Python", st["python"]))
    kv.append(("计算设备", "GPU · %s" % st["gpu"] if st["gpu"] else "CPU"))
    for k, v in kv:
        con.info("%s：%s" % (k, v))


# ---------------------------------------------------------------- 模块调度


def run_module(key: str, ctx: dict) -> dict:
    """运行单个模块，任何异常都收敛为失败状态。

    这里刻意不向上抛异常。一个模块的内部错误不应该让整轮检查中断，
    保证看到项目全貌。
    """
    title = C.MODULE_TITLES.get(key, key)

    # 阶段一尚未实现的模块，明确标为待建，而不是假装成功
    if key not in IMPLEMENTED:
        con.section(title)
        con.pending("该模块将在后续阶段实现")
        return {
            "key": key, "title": title,
            "status": "pending", "elapsed": 0.0,
            "detail": "后续阶段实现",
        }

    t0 = time.time()
    try:
        result = IMPLEMENTED[key](ctx)
        elapsed = time.time() - t0
        # ok 缺省为 True：模块未显式返回 ok 字段时按成功处理
        ok = bool(result.get("ok", True))
        # 等待数据是一个独立状态，不能算通过也不能算失败：
        # 算通过会掩盖「这一块还没真正跑过」，算失败会让检查者以为代码有问题。
        waiting = result.get("status") == "waiting_data"
        return {
            "key": key, "title": title,
            "status": "waiting" if waiting else ("ok" if ok else "failed"),
            "elapsed": elapsed,
            "result": result,
            "detail": "" if ok else str(result.get("reason", "未知原因")),
        }
    except Exception as exc:
        elapsed = time.time() - t0
        con.fail("%s 运行出错：%s" % (title, exc))
        con.muted("详情已写入 outputs/error_%s.txt" % key, indent=4)
        # 异常详情落盘到 outputs/error_<key>.txt，同名文件会被本次内容覆盖
        common.write_text(
            os.path.join(C.OUTPUT_DIR, "error_%s.txt" % key),
            traceback.format_exc(),
        )
        return {
            "key": key, "title": title,
            "status": "failed", "elapsed": elapsed,
            "detail": "%s: %s" % (type(exc).__name__, exc),
        }


# ---------------------------------------------------------------- 真实模块


def _mod_m0(ctx):
    """运行 M0 图像预处理；ctx["save_vis"] 决定是否输出可视化图。"""
    from modules import m0_preprocess
    return m0_preprocess.run(save_vis=ctx["save_vis"])


def _mod_m1(ctx):
    """运行 M1 传统视觉指标。"""
    from modules import m1_classic_cv
    return m1_classic_cv.run()


def _mod_m2(ctx):
    """运行 M2 鹦鹉主体检测。"""
    from modules import m2_detector
    return m2_detector.run()


def _mod_m3(ctx):
    """运行 M3 关键部位分割；默认加载已交付权重，force_retrain 为真时才重训。"""
    from modules import m3_segment
    # 与 M4 同一策略：权重随项目交付，默认只加载不训练。
    # 训练一次在 GPU 上要约十几分钟，不该让检查的人每次都等。
    return m3_segment.run(force_retrain=ctx.get("force_retrain", False))


def _mod_m4(ctx):
    """运行 M4 单类异常判别；默认部位级重建，ctx 中的 overall 为真时改走整体重建。"""
    from modules import m4_anomaly
    # 默认不强制重训：权重随项目交付，教师机上直接加载即可。
    # 只有权重缺失时才训练，训练信息会打印出来供运行者判断。
    #
    # 默认走部位级重建（B9 的改进方向），而不是整体重建。
    # 当前正式口径：部位级重建 10 轮、评估 49 张，误报率 4/49 = 8.2%（阈值 2.259）；
    # 整体重建 200 轮 20.4% 仅作旧基线。轮次历史实验见 config.py 与 README B14。
    # 想复现旧口径可传 --overall。
    if ctx.get("overall"):
        return m4_anomaly.run(force_retrain=ctx.get("force_retrain", False))
    return m4_anomaly.run_parts(force_retrain=ctx.get("force_retrain", False))


def _mod_m5(ctx):
    """运行 M5 粪便形态判别。"""
    from modules import m5_dropping
    return m5_dropping.run(force_retrain=ctx.get("force_retrain", False))


def _mod_m6(ctx):
    """运行 M6 双通道证据融合（纯规则层，无训练过程）。"""
    from modules import m6_fusion
    # M6 是规则层，没有训练过程，也没有权重，每次直接读前面模块的 JSON。
    return m6_fusion.run()


def _mod_m7(ctx):
    """运行 M7 网页界面自检；只做静态与依赖检查，不启动常驻服务。"""
    from web import pipeline
    # M7 是网页界面。这里的自检**不启动服务**，理由写在 pipeline.selfcheck
    # 的文档里：run.py 的定位是一次运行看完所有模块状态，若在这里起一个
    # 常驻服务，run.py 永不返回，后面的汇总打不出来，V1 与 V2 直接失效。
    #
    # 因此本模块只验证网页依赖的静态条件：判定基准可读、四个权重就位、
    # 静态资源齐备、multipart 解析自测通过。要真正打开界面，
    # 用 start.bat --web（或 python run.py --web）。
    return pipeline.selfcheck(verbose=True)


# 模块键到执行函数的映射；不在表里的键会被 run_module 当作「待建」处理
IMPLEMENTED = {
    "m0": _mod_m0,
    "m1": _mod_m1,
    "m2": _mod_m2,
    "m3": _mod_m3,
    "m4": _mod_m4,
    "m5": _mod_m5,
    "m6": _mod_m6,
    "m7": _mod_m7,
}


# ---------------------------------------------------------------- 汇总输出


def _status_marks(status: str) -> str:
    """把内部状态码翻译为中文标签，供终端汇总表与 summary.md 共用。"""
    # 未收录的状态原样返回，避免新增状态被显示成空白
    return {"ok": "通过", "failed": "失败", "pending": "待建",
            "waiting": "等待数据"}.get(status, status)


def write_summary(modules, env, generated_at, elapsed, out_path) -> bool:
    """生成 summary.md。

    内容与终端输出严格对应，行序也一致，这样事后核对时不必在两种格式之间换算。
    generated_at 是写盘时刻，elapsed 是从脚本启动到写盘前的完整耗时；两者由
    调用方与终端汇总共用同一组数值，避免两处各算一份时间而互相矛盾。
    返回是否成功写盘。
    """
    lines = []
    lines.append("# ParrotLens 运行结果汇总")
    lines.append("")
    lines.append("> 由 `run.py` 自动生成，与终端输出一致。")
    lines.append("")
    lines.append("> 生成时间：%s" % generated_at)
    lines.append("> 总耗时：%.2f 秒（从脚本启动计时，含数据准备与环境自检）" % elapsed)
    lines.append("")

    if env.get("synthetic_only"):
        lines.append("> **重要说明**：本次结果基于受控合成验证数据。")
        lines.append("> 合成数据的异常由程序按已知参数绘制，指标只证明处理管线连通、")
        lines.append("> 计算口径正确，**不构成对真实鹦鹉病变检出能力的证据**。")
        lines.append("> 真实性能须待阶段二采集真实照片后重新评估。")
        lines.append("")

    lines.append("## 模块状态")
    lines.append("")
    lines.append("| 模块 | 状态 | 耗时 |")
    lines.append("| --- | --- | --- |")
    for m in modules:
        lines.append("| %s | %s | %.2fs |" % (
            m["title"], _status_marks(m["status"]), m["elapsed"]))
    lines.append("")

    # 逐模块明细
    for m in modules:
        # 非 ok 模块不展开指标明细：等待数据补一段原因说明，其余情况仅保留在总表
        if m["status"] != "ok":
            # 数据未就位这类「等待」状态要单独说明，不能和失败混为一谈：
            # 失败说明程序有问题，等待说明是数据还没准备好，两者处置方式完全不同
            res = m.get("result", {})
            if res.get("status") == "waiting_data":
                lines.append("## %s" % m["title"])
                lines.append("")
                lines.append("> **状态：等待数据。** %s" % res.get("reason", ""))
                lines.append("")
            continue
        res = m.get("result", {})
        if m["key"] == "m0":
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("| 指标 | 数值 |")
            lines.append("| --- | --- |")
            lines.append("| 处理图片数 | %d |" % res.get("n_images", 0))
            lines.append("| 质量合格数 | %d |" % res.get("n_usable", 0))
            lines.append("| 合格率 | %s |" % common.pct(res.get("usable_ratio", 0)))
            lines.append("")

        elif m["key"] == "m1":
            thr_info = res.get("threshold", {})
            pfar = res.get("per_metric_far", {})
            pstats = res.get("per_metric_stats", {})

            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> 判别范式：**%s**。模型只学「正常长什么样」，"
                         "偏离正常即标记异常，不需要病鸟照片。" % res.get("paradigm", ""))
            lines.append("")

            lines.append("| 数据子集 | 规模 | 说明 |")
            lines.append("| --- | --- | --- |")
            lines.append("| 标定集 | %d 张 | 拟合参考分布与阈值 |" % res.get("n_fit", 0))
            lines.append("| 评估集 | %d 张 | 完全不参与任何参数确定 |" % res.get("n_eval", 0))
            lines.append("| 标定集被排除 | %d 张 | 质量不合格或主体定位不可靠 |"
                         % res.get("n_fit_rejected", 0))
            lines.append("| 评估集被排除 | %d 张 | 同上 |" % res.get("n_eval_rejected", 0))
            lines.append("")
            lines.append("> 数据域：%s。真实照片 %d 张可用，合成 %d 张。"
                         % ("真实拍摄" if res.get("domain") == "REAL" else "受控合成",
                            res.get("n_real_available", 0),
                            res.get("n_synthetic_available", 0)))
            lines.append("")

            lines.append("### 误报率（本范式唯一可实测指标）")
            lines.append("")
            far_ci = res.get("false_alarm_ci", {})
            lines.append("| 指标 | 数值 | 说明 |")
            lines.append("| --- | --- | --- |")
            lines.append("| 阈值 | z ≥ %.2f | 取自标定集 max-z 的 %.0f%% 分位 |"
                         % (res.get("threshold_used", 0),
                            (1 - thr_info.get("target_far", 0.05)) * 100))
            lines.append("| **误报率（点值）** | **%s** | %d / %d 张健康照片被报警 |"
                         % (common.pct(res.get("false_alarm_rate", 0)),
                            res.get("n_alarm", 0), res.get("n_eval", 0)))
            # 这里用 str.format 而不是 % 运算符：字符串里含「95%」这样的中文
            # 百分号，与 % 格式化的占位符冲突，会抛 unsupported format character。
            lines.append("| 误报率 95% 置信区间 | {} ~ {} | Wilson 区间 |".format(
                common.pct(far_ci.get("lo", 0)), common.pct(far_ci.get("hi", 0))))
            mz = res.get("maxz_stats", {})
            lines.append("| max-z 中位 | %s | 偏离正常模型的典型程度 |"
                         % common.fmt(mz.get("median"), 2))
            lines.append("| max-z 最大 | %s | 偏离最远的那一张 |"
                         % common.fmt(mz.get("max"), 2))
            lines.append("")
            lines.append("> **为什么必须报区间而不是只报点值。** 评估集只有 %d 张，"
                         "其中 %d 次误报。这个样本量下点值极不稳定，"
                         "只写一个数字会高估精度。"
                         % (res.get("n_eval", 0), res.get("n_alarm", 0)))
            if res.get("n_alarm", 0) == 0:
                lines.append("> 0 次报警不等于误报率为 0，"
                             "它只说明真实误报率很可能低于区间上界。")
            lines.append(">")
            lines.append("> **本项目不报告召回率与 AUC。** 手上没有真实病鸟照片，"
                         "任何召回数字都只能来自人造扰动，不能当作真实检出能力。")
            lines.append("> 这是主动选择的诚实口径，而不是遗漏。")
            lines.append("")

            # 退化指标在标定集上近似常数，z 恒约为 0、从未触发判定，
            # 却仍会出现在「误报贡献」表里。这里显式标成「不参与判定」，
            # 与网页端 web/static/app.js 的 degenerate 标注保持一致。
            degen_keys = [k for k, v in pfar.items() if v.get("degenerate")]
            if pfar:
                lines.append("### 各指标误报贡献")
                lines.append("")
                lines.append("| 指标 | 负责部位 | 误报率 | 误报数 | 参与判定 |")
                lines.append("| --- | --- | --- | --- | --- |")
                for k, v in sorted(pfar.items(), key=lambda kv: -kv[1]["far"]):
                    if v.get("degenerate"):
                        lines.append("| %s | %s | — | — | 否（退化） |" % (
                            v.get("label", k), v.get("part", "--")))
                    else:
                        lines.append("| %s | %s | %s | %d | 是 |" % (
                            v.get("label", k), v.get("part", "--"),
                            common.pct(v["far"]), v["n_alarm"]))
                lines.append("")
                n_eff = res.get("n_effective_metrics")
                if n_eff is not None:
                    msg = "有效指标 %s 个" % common.fmt(n_eff)
                    if degen_keys:
                        ref = res.get("reference", {})
                        items = []
                        for k in degen_keys:
                            lab = pfar.get(k, {}).get("label", k)
                            rel = ref.get(k, {}).get("rel_iqr")
                            if rel is not None:
                                items.append("%s（%s，四分位距/中位数 = %.6f）"
                                             % (lab, k, rel))
                            else:
                                items.append("%s（%s）" % (lab, k))
                        msg += "；退化指标 %d 个：%s，不参与 max-z 判定" % (
                            len(degen_keys), "、".join(items))
                    lines.append("> " + msg + "。")
                    if res.get("degenerate_rule"):
                        lines.append("> 判据：%s。" % res["degenerate_rule"])
                    lines.append("")
                lines.append("> 误报集中在哪个指标，说明该部位的正常范围界定得不够宽松，"
                             "或是该部位框本身定位不稳。")
                lines.append("")

            if pstats:
                lines.append("### 标定集与评估集的分布对照")
                lines.append("")
                lines.append("| 指标 | 标定集均值 | 评估集均值 | 偏移 |")
                lines.append("| --- | --- | --- | --- |")
                for k, v in pstats.items():
                    shift = v["mean"] - v["reference_mean"]
                    name = C.M1_METRIC_LABELS.get(k, k)
                    if k in degen_keys:
                        name += "（不参与判定）"
                    lines.append("| %s | %s | %s | %+.3f |" % (
                        name,
                        common.fmt(v["reference_mean"], 3),
                        common.fmt(v["mean"], 3), shift))
                lines.append("")
                lines.append("> 偏移接近 0 说明两批照片来自同一分布，参考分布可用。")
                lines.append("> 若某个指标偏移显著大于其他指标，说明该指标不稳定，"
                             "阈值对它不可靠，需要在报告中单列说明。")
                lines.append("")

            # 抽样展示：把部位归因以可读形式列出，作为 V8 可解释性的实例
            samples = res.get("samples", [])
            alarmed = [s for s in samples if s.get("parts")]
            if alarmed:
                lines.append("### 部位归因示例（报警样本）")
                lines.append("")
                lines.append("| 样本 | max-z | 命中部位 |")
                lines.append("| --- | --- | --- |")
                for s in alarmed[:8]:
                    parts = "、".join(p["part"] for p in s["parts"]) or "无"
                    lines.append("| `%s` | %.2f | %s |" % (
                        os.path.basename(s["path"]), s.get("max_z", 0), parts))
                lines.append("")
                lines.append("> 命中部位由越界指标归并而来，"
                             "这正是每个结论能给出具体证据、而不是只报一个总分的原因。")
                lines.append("> 单类范式下这些样本都是真实的健康鹦鹉，"
                             "它们出现在这里说明是误报，可作为改进依据。")
                lines.append("")

        elif m["key"] == "m2":
            # M2 以前在 summary.md 里只有摘要表的一行「通过 12.76s」，
            # 92.8% 这个核心数字完全看不到，教师翻文件无从核对。这里补明细段。
            conf = res.get("confidence_stats", {})
            ratio = res.get("area_ratio_stats", {})
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> 定位可用率是本模块的核心指标。它直接决定下游部位指标是否可信："
                         "框错了，所有部位数值都错。")
            lines.append("")
            lines.append("| 指标 | 数值 | 说明 |")
            lines.append("| --- | --- | --- |")
            lines.append("| 检测器 | %s | torchvision COCO 预训练，含 bird 类 |"
                         % res.get("model", "--"))
            lines.append("| 照片总数 | %d | 真实拍摄的健康鹦鹉 |" % res.get("n_images", 0))
            lines.append("| 成功检出 | %d | bird 类且超过置信度门槛 |" % res.get("n_detected", 0))
            lines.append("| **定位可用率** | **%s** | 核心指标，决定下游是否可信 |"
                         % common.pct(res.get("detection_rate", 0)))
            lines.append("| 置信度均值 | %s | -- |" % common.fmt(conf.get("mean"), 3))
            lines.append("| 置信度中位 | %s | 分布明显偏右 |" % common.fmt(conf.get("median"), 3))
            lines.append("| 主体占比中位 | %s | 接近 1.0 说明误框了整图 |"
                         % common.fmt(ratio.get("median"), 3))
            lines.append("| 置信度门槛 | %.2f | 实测 0.20~0.40 之间结果完全一致，"
                         "分布是断崖式的，不要再调 |" % res.get("conf_threshold", 0))
            lines.append("")
            lines.append("> 对照：改进前的纯图像启发式，同一批照片可用率仅 58%。"
                         "差距的根源不是参数没调好，而是判据本身——"
                         "「与背景颜色不同」无法区分鸟、笼子、栖木和人手，"
                         "训练过的检测器学到的是鸟的形状。")
            lines.append("")
            failed = res.get("failed_samples", [])
            if failed:
                # 列出全部未检出样本（此前只列前 5 张且无说明，读者会以为只有 5 张）
                lines.append("未检出的样本（共 %d 张）：" % len(failed))
                lines.append("")
                lines.append("| 样本 | 原因 |")
                lines.append("| --- | --- |")
                for f in failed:
                    lines.append("| `%s` | %s |" % (
                        os.path.basename(f.get("path", "")), f.get("reason", "--")))
                lines.append("")

        elif m["key"] == "m5":
            # M5 以前只报「等待数据」，数据到位后必须把两段产出都讲清：
            # 形态特征统计（直接可测）与二分类测试结果（V7）。
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> **本通道对外只输出粪便形态偏离程度，不输出具体病名。**"
                         "二分类结果内部诊断用，用于报告独立测试集上的图像分类准确率；"
                         "训练数据全部来自家禽，未经鹦鹉粪便验证。")
            lines.append("")

            cls = res.get("classification", {}) or {}
            acc = cls.get("accuracy")
            lines.append("### 数据规模")
            lines.append("")
            lines.append("| 项目 | 数量 | 说明 |")
            lines.append("| --- | --- | --- |")
            lines.append("| 家禽粪便样本 | %d | D2 公开数据集四类 |" % res.get("n_poultry", 0))
            lines.append("| 自建鹦鹉粪便 | %d | 无法获得，故本物种未验证 |" % res.get("n_parrot", 0))
            lines.append("| 训练 / 验证 / 测试划分 | %d / %d / %d | "
                         "按原始四类分层，固定种子 |"
                         % (res.get("n_train", 0), res.get("n_val", 0),
                            res.get("n_test", 0)))
            if res.get("max_images"):
                lines.append("| 训练实际抽样上限 | %d 张 | 训练集按类别等比抽样，"
                             "验证集与测试集不抽样；非全量训练 |"
                             % res.get("max_images", 0))
            else:
                lines.append("| 训练抽样 | 无 | 使用完整训练集（%d 张）；"
                             "验证集与测试集不抽样 |" % res.get("n_train", 0))
            lines.append("| 形态特征抽样 | %d | 每类最多 200 张 |"
                         % res.get("n_features_analyzed", 0))
            lines.append("")

            if acc is not None:
                lines.append("### 二分类测试（独立测试集，内部诊断，不对外输出病名）")
                lines.append("")
                lines.append("| 指标 | 数值 | 说明 |")
                lines.append("| --- | --- | --- |")
                lines.append("| **总体准确率** | **%s** | %d / %d 张分类正确 |"
                             % (common.pct(acc), cls.get("n_correct", 0),
                                cls.get("n_eval", 0)))
                lines.append("| 验收门槛 V7 | 0.90 | %s |"
                             % ("**达标**" if acc >= 0.90 else "**未达标**"))
                lines.append("| 输入尺寸 | %d | 原图 224，降采样以适配 CPU |"
                             % res.get("input_size", 0))
                ti = res.get("train_info", {}) or {}
                if ti.get("best_val_acc") is not None:
                    lines.append("| 验证集最佳准确率（仅用于挑选最佳权重） | %s | "
                                 "不用于最终验收 |"
                                 % common.pct(ti.get("best_val_acc", 0)))
                if ti.get("train_seconds"):
                    lines.append("| 训练耗时 | %s 秒 | CPU 上可接受 |"
                                 % common.fmt(ti["train_seconds"], 1))
                lines.append("")

                per = cls.get("per_class", {})
                if per:
                    lines.append("### 逐类表现")
                    lines.append("")
                    lines.append("| 类别 | 样本数 | 精确率 | 召回率 | F1 |")
                    lines.append("| --- | --- | --- | --- | --- |")
                    for k, v in per.items():
                        lines.append("| %s | %d | %s | %s | %s |" % (
                            v.get("label", k), v.get("n", 0),
                            common.pct(v.get("precision", 0)),
                            common.pct(v.get("recall", 0)),
                            common.fmt(v.get("f1"), 3)))
                    lines.append("")
                    lines.append("> 二分类由 D2 四类标签合并而来：三类病征合并为「形态异常」，"
                                 "健康类 2404 张、异常类 5663 张，存在类别不平衡。"
                                 "这一点是限制，不是可以忽略的细节。")
                    lines.append("")

            feats = res.get("feature_stats", {})
            if feats:
                lines.append("### 各标签下的形态特征均值")
                lines.append("")
                labels = list(feats.keys())
                keys = list(next(iter(feats.values())).keys())
                lines.append("| 特征 | " + " | ".join(labels) + " |")
                lines.append("| --- |" + " --- |" * len(labels))
                for k in keys:
                    cells = [common.fmt(feats[lb][k]["mean"], 3) for lb in labels]
                    lines.append("| %s | %s |" % (k, " | ".join(cells)))
                lines.append("")
                lines.append("> 形态特征不需要训练即可测量，因此它们是可复核的证据；"
                             "二分类只是证明这些特征确实携带判别信息。")
                lines.append("")

            lines.append("> **必须一并说明的局限**：训练数据是鸡的粪便，"
                         "四类标签是鸡的疾病。鹦鹉粪便异常的成因"
                         "（多尿症、肝病致尿酸变绿、未消化种子、饮食性变色）"
                         "与之完全不同。因此本通道输出限定为形态偏离程度，"
                         "不解释为任何病症。")
            lines.append("")

        elif m["key"] == "m6":
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> 融合方式是**可解释规则层**，不是机器学习模型。"
                         "每条判定都能倒查到是哪一路通道、哪条规则触发的。")
            lines.append("")

            ev = res.get("evidence", {}) or {}
            pos = ev.get("posture", {}) or {}
            drop_ = ev.get("dropping", {}) or {}
            lines.append("### 证据来源")
            lines.append("")
            lines.append("| 通道 | 状态 | 参与模块 |")
            lines.append("| --- | --- | --- |")
            lines.append("| 体态 | %s | %s |" % (
                "可用" if pos.get("available") else "缺失",
                "、".join(pos.get("source", [])) or "--"))
            lines.append("| 粪便 | %s | %s |" % (
                "可用" if drop_.get("available") else "缺失",
                "、".join(drop_.get("source", [])) or "--"))
            lines.append("")

            lines.append("### 判定规则与自检")
            lines.append("")
            lines.append("| 证据组合 | 判定 | 命中规则 |")
            lines.append("| --- | --- | --- |")
            for c in res.get("rule_checks", []):
                lines.append("| %s | %s | %s |" % (
                    c.get("case", ""), c.get("verdict", ""), c.get("rule", "")))
            lines.append("")
            n_ok = res.get("n_rules_ok", 0)
            n_tot = res.get("n_rules_total", 0)
            lines.append("> 共 6 条规则（R0–R5），规则自检用例 **%d / %d 通过**。"
                         % (n_ok, n_tot))
            if res.get("rule_problems"):
                lines.append("> 存在问题：%s" % "；".join(res["rule_problems"]))
            else:
                lines.append("> 覆盖了三档判定的全部证据组合，"
                             "包括两路都缺的降级路径。")
            lines.append("")

            live = res.get("live_evidence_ratio", {}) or {}
            if live:
                lines.append("### 真实数据距阈值的倍数")
                lines.append("")
                lines.append("| 指标 | 倍数 | 含义 |")
                lines.append("| --- | --- | --- |")
                for k, v in live.items():
                    lines.append("| %s | %.2f | 大于 1.0 表示已越界 |" % (k, v))
                lines.append("")

            lines.append("> **本模块不报融合准确率。** 报准确率需要"
                         "「正确的最终结论」作为标签，而项目 97 张鹦鹉全为健康态、"
                         "没有病鸟样本，无法验证「建议就医」这类判定。"
                         "规则的正确性通过规则审查与边界用例自检保证，"
                         "而不是通过测试集准确率——这与全项目"
                         "「只报误报率、不报召回率」是同一条诚实口径。")
            lines.append("")
            lines.append("> 粪便通道只提供形态偏离程度，因此本模块的判定中"
                         "**不含任何病名**。")
            lines.append("")

        elif m["key"] == "m3":
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> 分割分两级监督，两级只能各报各口径的指标，不可混用。")
            lines.append("")
            fg = res.get("foreground_metrics", {})
            pt = res.get("part_metrics", {})
            lines.append("| 级别 | 监督来源 | 指标 | 数值 |")
            lines.append("| --- | --- | --- | --- |")
            lines.append("| 前景级 | CUB 官方二值掩码（逐像素真实标注） | mIoU | %s |"
                         % common.fmt(fg.get("miou"), 4))
            lines.append("| 前景级 | 同上 | Dice | %s |" % common.fmt(fg.get("dice"), 4))
            lines.append("| 部位级 | 由 15 个关键点导出的弱标签 | 一致度 | %s |"
                         % common.fmt(pt.get("agreement"), 4))
            lines.append("")
            lines.append("> **前景级可以报 mIoU 与 Dice**，因为它有 CUB 官方逐像素标注。")
            lines.append("> **部位级只能报「与关键点导出标签的一致度」**："
                         "CUB 官方掩码是二值的，不含眼周、蜡膜、躯干羽毛这些部位类别，"
                         "部位标签由 15 个关键点按固定半径生成，属于弱监督；"
                         "该一致度只在弱标签像素上统计，预测为背景或错误部位均计入漏检。")
            lines.append("> 把部位级数字说成「人工像素级 mIoU」是过度声称，答辩时会被直接问倒。")
            lines.append("")
            if res.get("n_train"):
                lines.append("- 训练样本 %d 张，输出类别数 %d，参数量 %s"
                             % (res.get("n_train", 0), res.get("n_classes", 0),
                                common.fmt(res.get("param_count"))))
                protocol = res.get("split_protocol", "unknown")
                eval_n = (res.get("n_test") if res.get("n_test") is not None
                          else res.get("n_val", 0))
                lines.append("- 划分协议：%s，评估集 %d 张" % (protocol, eval_n))
                # 加载权重时没有训练耗时，也没有 final_loss，此时不该打印成 0。
                # 早先无条件打印，结果 summary 里出现「耗时 0 秒、最终损失 0」
                # 这种明显不实的数字，读的人会以为是训练没跑。
                if res.get("train_seconds"):
                    lines.append("- 训练设备 %s，耗时 %s 秒，最终损失 %s"
                                 % (res.get("device", "--"),
                                    common.fmt(res.get("train_seconds"), 1),
                                    common.fmt(res.get("final_loss"), 6)))
                else:
                    lines.append("- 评估设备 %s（加载已交付权重，本次未重新训练）"
                                 % res.get("device", "--"))
                v5 = res.get("v5_threshold") or {}
                if v5:
                    lines.append("- V5 门槛：mIoU ≥ %.2f、Dice ≥ %.2f，**%s**"
                                 % (v5.get("miou", 0), v5.get("dice", 0),
                                    "达标" if res.get("v5_passed") else "未达标"))
                if res.get("has_foreground_masks") is False:
                    lines.append("- **注意**：官方二值掩码缺失，前景标签由关键点近似，"
                                 "前景级指标不可信")
                lines.append("")

        elif m["key"] == "m4":
            # M4 同样只有摘要表里一行，误报率这个数字在文件里看不到。
            lines.append("## %s" % m["title"])
            lines.append("")
            lines.append("> 判别范式：**%s**。只学健康样本的重建规律，"
                         "重建误差高即标记异常，不需要病鸟照片。"
                         % res.get("paradigm", "autoencoder 单类异常检测"))
            lines.append("")

            # 部位级重建与整体重建的字段不同，分开渲染，避免把两种口径混成一张表
            if res.get("mode"):
                lines.append("> 重建粒度：**%s**。%s"
                             % (res["mode"],
                                "每个部位与自己的健康基线比较，"
                                "以吸收品种、羽色等个体差异。" if "部位" in str(res.get("mode")) else ""))
                lines.append("")
                mask_src = res.get("mask_source", "--")
                src_note = ("M3 真实掩码" if mask_src == "m3_mask"
                            else "几何比例近似（M3 权重不可用时的降级路径）")
                lines.append("| 指标 | 数值 | 说明 |")
                lines.append("| --- | --- | --- |")
                lines.append("| 部位切分来源 | %s | %s |" % (mask_src, src_note))
                lines.append("| **误报率（点值）** | **%s** | %d / %d 张健康照片被报警 |"
                             % (common.pct(res.get("false_alarm_rate", 0)),
                                res.get("n_alarm", 0), res.get("n_eval", 0)))
                ci4 = res.get("false_alarm_ci", {})
                lines.append("| 误报率 95% 置信区间 | {} ~ {} | Wilson 区间 |".format(
                    common.pct(ci4.get("lo", 0)), common.pct(ci4.get("hi", 0))))
                lines.append("| 阈值 | %s | 标定集 max-z 的 %.0f%% 分位 |"
                             % (common.fmt(res.get("threshold"), 3),
                                (1 - res.get("target_far", 0.05)) * 100))
                mz4 = res.get("maxz_stats", {})
                # 部位数按 active_parts 动态生成，当前为眼周、蜡膜、躯干羽毛三个部位。
                ppf = res.get("per_part_far", {})
                part_labels = {k: v.get("label", k) for k, v in ppf.items()}
                active_parts = res.get("active_parts") or []
                if active_parts:
                    active_names = "、".join(
                        part_labels.get(k, k) for k in active_parts)
                    active_desc = "%d 个部位（%s）" % (
                        len(active_parts), active_names)
                else:
                    active_desc = "各部位"
                lines.append("| max-z 中位 | %s | %s中的最大偏离 |"
                             % (common.fmt(mz4.get("median"), 2), active_desc))
                lines.append("| 参数量 | %s | %s共享同一模型，误差分部位统计 |"
                             % (common.fmt(res.get("param_count")), active_desc))
                lines.append("")
                if ppf:
                    lines.append("### 各部位的误报贡献")
                    lines.append("")
                    lines.append("| 部位 | 误报率 | 误报数 | 健康基线均值 |")
                    lines.append("| --- | --- | --- | --- |")
                    for k, v in ppf.items():
                        label = v.get("label", k)
                        lines.append("| %s | %s | %d | %s |" % (
                            label, common.pct(v.get("far", 0)),
                            v.get("n_alarm", 0),
                            common.fmt(v.get("baseline_mean"), 5)))
                    lines.append("")
                    lines.append("> 误报集中在哪个部位，说明该部位的正常范围界定得不够宽松。")
                    lines.append("")
            else:
                tr = res.get("train_error_stats", {})
                ev = res.get("eval_error_stats", {})
                ci4 = res.get("false_alarm_ci", {})
                lines.append("| 指标 | 数值 | 说明 |")
                lines.append("| --- | --- | --- |")
                lines.append("| 阈值 | %s | 标定集重建误差的 %.0f%% 分位 |"
                             % (common.fmt(res.get("threshold"), 6),
                                (1 - res.get("target_far", 0.05)) * 100))
                lines.append("| 标定集误差均值 | %s | %d 张训练样本 |"
                             % (common.fmt(tr.get("mean"), 6), res.get("n_train", 0)))
                lines.append("| 评估集误差均值 | %s | %d 张，与标定集接近说明没过度拟合 |"
                             % (common.fmt(ev.get("mean"), 6), res.get("n_eval", 0)))
                lines.append("| **误报率（点值）** | **%s** | %d / %d 张健康照片被报警 |"
                             % (common.pct(res.get("false_alarm_rate", 0)),
                                res.get("n_alarm", 0), res.get("n_eval", 0)))
                lines.append("| 误报率 95% 置信区间 | {} ~ {} | Wilson 区间 |".format(
                    common.pct(ci4.get("lo", 0)), common.pct(ci4.get("hi", 0))))
                lines.append("| 参数量 | %s | 刻意压小的容量，防小样本记忆 |"
                             % common.fmt(res.get("param_count")))
                lines.append("")
            m4_far = res.get("false_alarm_rate", 0.0)
            m4_v6 = "达标" if m4_far <= 0.15 else "未达标"
            lines.append("> **M4 的误报率 %s，V6 门槛为 15%%：%s；"
                         "M1 手工指标为 6.8%%。详见 README B9、B14 与 V6。**"
                         % (common.pct(m4_far), m4_v6))
            lines.append("> 当前配置为三个部位、部位级重建 10 轮；"
                         "该方案对训练轮次和部位配置敏感，结果如实报告。")
            lines.append("> 当前如实报告，不做掩盖。")
            lines.append("")

    lines.append("## 结果文件")
    lines.append("")
    # 固定清单按顺序列出结果文件是否存在；用 ✓/✗ 直接给出，不必让人逐个目录翻
    for name in ("m1_result.json", "m2_result.json", "m3_result.json",
                 "m4_result.json", "m5_result.json", "m6_result.json"):
        p = os.path.join(C.OUTPUT_DIR, name)
        mark = "✓" if os.path.exists(p) else "✗"
        lines.append("- `outputs/%s` %s" % (name, mark))
    # summary.md 就是正在写的这份文件，写盘前检查它是否存在没有意义：首次运行时
    # 会把自己标成 ✗。是否写入成功由返回值交给 main 报告，所以这里直接标本次生成。
    lines.append("- `outputs/summary.md` ✓（本次生成）")
    lines.append("- `outputs/vis/m0/` 预处理结果图")
    lines.append("- `outputs/vis/m1/` 部位框可视化（报警 / 未报警两类样本）")
    lines.append("")

    text = "\n".join(lines)
    return bool(common.write_text(out_path, text))


# ---------------------------------------------------------------- 主流程


def main(argv=None) -> int:
    """命令行入口：解析参数、按需准备数据、依次运行模块并写出汇总。

    --web 直接转入网页服务并返回其退出码；批量流程返回 0（全部通过）、
    1（存在失败模块）或 2（依赖缺失，提前中止）。
    """
    # 参数分三组：批量调度（--only / --build-data / --no-vis / --rebuild-demo）、
    # 重训与口径（--retrain / --overall）、网页模式（--web / --port / --open-browser）
    parser = argparse.ArgumentParser(
        description="ParrotLens 家养鹦鹉健康外观筛查系统 · 统一入口")
    parser.add_argument("--only", default="",
                        help="只运行指定模块，逗号分隔，例如 m0,m1")
    parser.add_argument("--build-data", action="store_true",
                        help="运行前重建数据索引")
    parser.add_argument("--no-vis", action="store_true",
                        help="不输出可视化图片，只出数字")
    parser.add_argument("--rebuild-demo", action="store_true",
                        help="强制重新生成受控验证集")
    parser.add_argument("--retrain", action="store_true",
                        help="强制重新训练 M3、M4、M5（默认加载已交付的权重）")
    parser.add_argument("--overall", action="store_true",
                        help="M4 改用整体重建（旧口径，误报率 20.4%%）；"
                             "默认走部位级重建（8.2%%）")
    parser.add_argument("--web", action="store_true",
                        help="启动网页界面（M7），不跑批量模块；"
                             "启动后浏览器打开 http://127.0.0.1:8765")
    parser.add_argument("--port", type=int, default=None,
                        help="网页界面的端口，默认取 config.WEB_PORT（8765）")
    # 内部开关：只由 start_web.bat 传入，因此不写进 --help 的业务说明里。
    # 用 SUPPRESS 隐藏是为了不让教师看到一条「用户根本不会手敲」的参数，
    # 但必须显式声明，否则 argparse 会报 unrecognized arguments 直接拒掉。
    parser.add_argument("--open-browser", dest="open_browser",
                        action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    # 该分支直接返回 server.main 的退出码：不创建输出目录、不跑批量模块，
    # 也不会生成 outputs/summary.md；网页模式与批量评估是互斥路径。
    # 网页界面走独立分支：它是一个常驻服务，与批量评估的语义完全不同。
    # 若不先分流而让它落进下面的流程，就会先跑一遍前七个批量模块、
    # 再启动服务——用户双击 start.bat --web 后要白等 84 秒。
    if args.web:
        from web import server
        web_argv = []
        if args.port is not None:
            web_argv = ["--port", str(args.port)]
        if args.open_browser:
            # 只有 start_web.bat 会带这个开关，命令行 --web 不会开浏览器
            web_argv.append("--open-browser")
        return server.main(web_argv)

    # 统一 UTF-8 输出，避免 Windows 重定向终端时中文打印抛 UnicodeEncodeError
    con.setup_stdio()
    # 整轮计时从脚本启动就开始，包含数据索引检查、环境自检与模块执行；
    # 这样终端与 summary.md 的“总耗时”是同一段完整运行，不会漏掉准备阶段。
    run_started = time.time()

    # 输出目录在此集中创建；后续各模块只负责往这些目录写文件
    common.ensure_dirs(C.OUTPUT_DIR, C.VIS_DIR,
                       os.path.join(C.VIS_DIR, "m0"),
                       os.path.join(C.VIS_DIR, "m1"))

    # 数据索引缺失或失效时自动构建，不让使用者卡在这一步
    need, why = data_needs_rebuild()
    if args.build_data or need or args.rebuild_demo:
        con.title("ParrotLens 数据准备")
        if why:
            con.info("重建原因：%s" % why)
        from data import build_dataset
        # force 只控制合成验证集是否重画，不控制真实数据扫描；本分支总会重建索引
        build_dataset.build(force=args.rebuild_demo)
    elif why:
        con.warn(why)

    env = check_env()
    print_env(env)

    if env["missing_pkgs"]:
        # 依赖缺失时后续模块必然导入失败，这里直接以退出码 2 中止，不再跑任何模块
        con.fail("依赖缺失，无法继续。请按上方提示安装后重试。")
        return 2

    # 决定要跑哪些模块
    if args.only:
        wanted = [k.strip().lower() for k in args.only.split(",") if k.strip()]
        unknown = [k for k in wanted if k not in C.MODULE_ORDER]
        if unknown:
            con.warn("忽略未知模块：%s" % ", ".join(unknown))
        # 过滤未知键后仍按 config.MODULE_ORDER 排序，保证终端表格与 summary.md
        # 的行序稳定，不受用户输入顺序影响
        keys = [k for k in C.MODULE_ORDER if k in wanted]
    else:
        keys = list(C.MODULE_ORDER)

    # ctx 是各 _mod_* 共享的运行上下文：只放命令行开关与只读环境快照，各模块只读
    ctx = {"save_vis": not args.no_vis, "env": env,
           "force_retrain": bool(args.retrain),
           "overall": bool(args.overall)}

    results = []
    # 按 keys 顺序串行执行；单模块异常已在 run_module 内收敛，不会中断这里
    for key in keys:
        results.append(run_module(key, ctx))

    # 汇总：耗时与写盘时刻只取一次，终端汇总行与 summary.md 共用这两个变量
    elapsed = time.time() - run_started
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    con.title("汇总")
    # 终端汇总表与 summary.md 都从同一份 results 渲染，状态文字统一走 _status_marks
    con.table(
        ["模块", "状态", "耗时"],
        [[r["title"], _status_marks(r["status"]), "%.2fs" % r["elapsed"]]
         for r in results],
        aligns=["left", "left", "right"],
    )

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_fail = sum(1 for r in results if r["status"] == "failed")
    n_pend = sum(1 for r in results if r["status"] == "pending")
    n_wait = sum(1 for r in results if r["status"] == "waiting")
    con.info("通过 %d 个，失败 %d 个，待建 %d 个，等待数据 %d 个，总耗时 %.2f 秒"
             % (n_ok, n_fail, n_pend, n_wait, elapsed))

    out_path = os.path.join(C.OUTPUT_DIR, "summary.md")
    summary_ok = write_summary(results, env, generated_at, elapsed, out_path)
    if summary_ok:
        con.ok("结果已写入 outputs/summary.md")
    else:
        con.fail("结果文件写入失败：outputs/summary.md")

    if n_fail or not summary_ok:
        # 只要有一个模块失败就以 1 退出，便于外层脚本或教师判断是否全部通过
        if n_fail:
            con.warn("存在失败模块，详情见 outputs/error_*.txt")
        else:
            con.warn("汇总文件未写成功")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
