# -*- coding: utf-8 -*-
"""modules 包：七个处理模块。

各模块对外只暴露一个 run 入口，返回统一结构的结果字典，
由 run.py 负责调度。模块之间不互相调用，只通过 outputs/ 下的 JSON 解耦，
这样单个模块可以脱离整条链路独立调试。

注意这里只列入**已经实现**的模块。原先 __all__ 只写了 m0、m1 两个，
是阶段一留下的，之后新增的都没同步，容易让人以为其余模块不存在。
现在按实际补齐到 m6。
"""

from __future__ import annotations

__all__ = [
    "m0_preprocess",
    "m1_classic_cv",
    "m2_detector",
    "m3_segment",
    "m4_anomaly",
    "m5_dropping",
    "m6_fusion",
]
