@echo off
echo ===================================================
echo Setting up AI-Based Handwritten Text Recognition
echo ===================================================

echo.
echo Checking for Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python is not installed or not in PATH. Please install Python 3.8+ and try again.
    pause
    exit /b
)

echo.
echo Creating Virtual Environment (venv)...
if not exist "venv" (
    python -m venv venv
    echo Virtual environment created successfully.
) else (
    echo Virtual environment already exists.
)

echo.
echo Activating Virtual Environment...
call venv\Scripts\activate.bat

echo.
echo Installing Requirements (This might take a while)...
pip install -r requirements.txt

echo.
echo Starting Application...
streamlit run app/app.py

pause
