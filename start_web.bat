@echo off
rem ============================================================================
rem  ParrotLens 网页界面双击入口
rem
rem  用途：给「打开网页界面」这件事一个独立入口，双击即用，不必记 --web 参数。
rem
rem  设计取舍：本文件**不复制**解释器探测、依赖检查、错误提示那一整套逻辑，
rem  只用一行 call 转调 start.bat。理由是那套逻辑（含 chcp 936 与 CRLF 两个
rem  已实测的坑）已经在 start.bat 里验证过，复制一份出来以后改一处忘一处，
rem  就会把同样的坑再踩一遍。转调还能让参数继续透传，
rem  例如 start_web.bat --port 8766。
rem
rem  与 start.bat --web 的唯一区别：多传一个内部开关 --open-browser，
rem  让服务起来后自动用默认浏览器打开页面。命令行方式不会开浏览器。
rem
rem  编码要求：GBK(936) + CRLF。LF 会让 cmd 把一行拆成多段执行。
rem ============================================================================
chcp 936 >nul
cd /d "%~dp0"

echo.
echo [信息] 正在启动网页界面，服务起来后会自动打开浏览器。
echo        停止服务：在本窗口按 Ctrl+C
echo.

rem --web 让 run.py 跳过前七个模块直接起服务；
rem --open-browser 是本入口专用的内部开关，服务监听成功后开浏览器。
rem 若用户显式要 --help/-h，就不补 --web，否则帮助信息会被 --web 分支截掉；
rem 其余情况一律按「启动网页界面」处理。
set "WANTHELP="
for %%a in (%*) do (
    if /i "%%a"=="--help" set "WANTHELP=1"
    if /i "%%a"=="-h" set "WANTHELP=1"
)
if defined WANTHELP (
    call "%~dp0start.bat" %*
) else (
    call "%~dp0start.bat" --web --open-browser %*
)

set "RC=%ERRORLEVEL%"
exit /b %RC%
