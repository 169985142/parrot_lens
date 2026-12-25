@echo off
rem ============================================================================
rem  ParrotLens 启动入口
rem
rem  编码要求：本文件必须存为 GBK(936) + CRLF。
rem    - chcp 936 必须紧跟在 @echo off 之后。实测过：不设代码页时，
rem      cmd 会用当前代码页解释文件里的中文路径，导致 if exist 判定失败，
rem      于是明明文件存在却报「不存在」。这是本轮修 start.bat 时实测到的。
rem    - LF 换行会让 cmd 把一行拆成多段执行，出现一堆
rem      「'xxx' is not recognized」。改完必须转回 CRLF。
rem ============================================================================
chcp 936 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   ParrotLens   家养鹦鹉健康外观筛查系统
echo   智能图像处理课程期末考核
echo ============================================================
echo.

rem ---------- 1. 定位可用的 Python 解释器 ----------
rem
rem  只判断「文件存在」是不够的：本机 D:\tool\002\python.exe 确实存在，
rem  但没有装 numpy 与 opencv，选中它会在 run.py 里崩在 import 上。
rem  因此每个候选都要实际执行一次 import 验证，通过才算数。
rem
rem  候选顺序（命中即停）：
rem    1) 项目内虚拟环境（教师机的标准做法，见 README）
rem    2) 同级 shiny_lens 的虚拟环境（本机已实测可用；教师机没有就跳过）
rem    3) py 启动器指向的 3.13 / 3（自动解析成真实路径）
rem    4) PATH 里的 python
rem
set "PYEXE="
set "PYFROM="

call :try "%~dp0.venv\Scripts\python.exe" "项目内 .venv"
if defined PYEXE goto :found

call :try "%~dp0..\shiny_lens\.venv\Scripts\python.exe" "同级 shiny_lens 虚拟环境"
if defined PYEXE goto :found

call :try_py "3.13" "py 启动器 3.13"
if defined PYEXE goto :found

call :try_py "3" "py 启动器 3"
if defined PYEXE goto :found

for /f "delims=" %%p in ('where python 2^>nul') do (
    if not defined PYEXE call :try "%%p" "PATH 中的 python"
)
if defined PYEXE goto :found

goto :nopython

:found
echo [信息] 已选用 Python 解释器
echo        来源：!PYFROM!
echo        路径：!PYEXE!
echo.

rem ---------- 2. 依赖检查（对选中的解释器再确认一次） ----------
rem  选候选时已经验过，这里保留一次显式检查，是为了在提示里
rem  把「缺什么」说清楚，而不是让 run.py 崩在 import 上。
"!PYEXE!" -c "import numpy, cv2" >nul 2>nul
if errorlevel 1 (
    echo [错误] 该解释器缺少运行依赖（需要 numpy 与 opencv-python）。
    echo        请在 PowerShell 中执行：
    echo            "!PYEXE!" -m pip install -r requirements.txt
    echo.
    echo 按任意键关闭窗口...
    pause >nul
    exit /b 1
)
echo [信息] 依赖检查通过

rem ---------- 3. 判断运行模式 ----------
rem 网页界面（M7）已是 run.py 的第八个模块，默认流程会跑它的静态自检，
rem 但不常驻服务。要让浏览器能打开界面，必须显式加 --web。
set "ISWEB="
for %%a in (%*) do (
    if /i "%%a"=="--web" set "ISWEB=1"
)

if defined ISWEB (
    echo.
    echo [信息] 启动网页界面（M7）：跳过前七个模块，直接起服务
    echo        服务起来后，请在浏览器打开：
    echo            http://127.0.0.1:8765
    echo        停止服务：在本窗口按 Ctrl+C
    echo        端口被占用时，换端口启动：
    echo            start.bat --web --port 8766
    echo ------------------------------------------------------------
) else (
    echo.
    echo [信息] 本次运行完整流程（M0~M7），预计 1 分钟左右
    echo        M7 只做网页界面的静态自检，不会打开浏览器。
    echo        要看网页界面，请另开一次并加 --web：
    echo            start.bat --web
    echo ------------------------------------------------------------
)

rem ---------- 4. 执行主程序 ----------
echo.
echo [信息] 开始执行 run.py %*
echo ------------------------------------------------------------
rem -u 强制不缓冲，否则窗口里日志会长时间空白，容易被误认为卡死
"!PYEXE!" -u "%~dp0run.py" %*

set "RC=%ERRORLEVEL%"
echo ------------------------------------------------------------

if defined ISWEB (
    if "%RC%"=="0" (
        echo [完成] 网页界面已正常退出。
    ) else (
        echo [注意] 网页界面退出码为 %RC%，请查看上方提示。
    )
) else (
    if "%RC%"=="0" (
        echo [完成] 全部模块运行结束，结果见 outputs\summary.md
        echo        要打开网页界面，请再运行一次：start.bat --web
    ) else (
        echo [注意] 程序返回码为 %RC%，失败详情见 outputs 目录下的 error_*.txt
    )
)

echo.
echo 按任意键关闭窗口...
pause >nul
exit /b %RC%

rem ---------- 子程序：候选验证 ----------
rem  :try      给定一个可执行文件路径，验证存在且依赖齐全
rem  :try_py   给定一个 py 启动器版本号，先解析成真实路径再交给 :try
rem
rem  注意：子程序必须放在 exit /b 之后，否则会顺着执行下去。

:try
set "CAND=%~1"
set "TAG=%~2"
if not exist "!CAND!" (
    goto :eof
)
"!CAND!" -c "import numpy, cv2" >nul 2>nul
if errorlevel 1 (
    goto :eof
)
set "PYEXE=!CAND!"
set "PYFROM=!TAG!"
goto :eof

:try_py
set "PYVER=%~1"
set "TAGP=%~2"
set "RESOLVED="
for /f "delims=" %%p in ('py -%PYVER% -c "import sys;print(sys.executable)" 2^>nul') do (
    set "RESOLVED=%%p"
)
if not defined RESOLVED (
    goto :eof
)
call :try "!RESOLVED!" "!TAGP!"
goto :eof

:nopython
echo [错误] 没有找到可用的 Python 解释器。
echo.
echo        已尝试以下候选，均不可用：
echo          1) 项目内 .venv\Scripts\python.exe            —— 不存在
echo          2) 同级 shiny_lens 的 .venv\Scripts\python.exe —— 不存在
echo          3) py 启动器（3.13 / 3）                       —— 无可用版本或没装 numpy/opencv
echo          4) PATH 中的 python                            —— 未找到或没装 numpy/opencv
echo.
echo        要求：Python 3.10 以上，且已安装 numpy 与 opencv-python。
echo.
echo        请任选一种方式处理：
echo          方式一：在本项目目录下创建虚拟环境（推荐，教师机也用这个）
echo              python -m venv .venv
echo              .venv\Scripts\python.exe -m pip install -r requirements.txt
echo          方式二：已装 Python 但缺依赖，直接补装
echo              python -m pip install -r requirements.txt
echo          方式三：把已实测可用的虚拟环境复制或链接到项目的 .venv，例如
echo              mklink /J .venv "完整路径\shiny_lens\.venv"
echo.
echo 按任意键关闭窗口...
pause >nul
exit /b 1
