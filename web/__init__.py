# -*- coding: utf-8 -*-
"""M7 网页界面。

本包只依赖 Python 标准库与项目自身的 modules/utils，不引入 Flask 等
任何第三方 Web 框架。理由写在 README 第 9 节：教师机检查时只需 CPU、
不装新依赖、不联网，双击 start.bat --web 即可打开。

包内分工：
  - pipeline.py：单次判定的编排层，输入两张图的字节，输出结构化结论；
  - server.py：HTTP 服务与 multipart 解析，不含任何判定逻辑。

把「判定」与「通信」分开，是为了让判定部分能脱离 HTTP 被直接测试，
不会出现「测试网页就要起服务占端口」的麻烦。
"""
