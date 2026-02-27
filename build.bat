@echo off
chcp 65001 >nul
echo ========================================
echo   D2VP Build Script
echo ========================================
echo.

:: 激活上级目录的 venv 虚拟环境
echo [INFO] Activating virtual environment...
call "%~dp0..\venv\Scripts\activate.bat"
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate venv. Make sure ..\venv exists.
    pause
    exit /b 1
)

:: 验证 Python 版本
python --version
if %errorlevel% neq 0 (
    echo [ERROR] Python not found in venv
    pause
    exit /b 1
)

:: 安装/更新 PyInstaller
echo.
echo [INFO] Ensuring PyInstaller is installed...
pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple -q

:: 开始打包
echo.
echo [INFO] Building D2VP.exe with PyInstaller...
pyinstaller build_exe.spec --clean -y
if %errorlevel% neq 0 (
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo   Build Complete!
echo   Output: dist\D2VP.exe
echo ========================================
echo.
echo You can now copy D2VP.exe to any Windows PC!
pause
