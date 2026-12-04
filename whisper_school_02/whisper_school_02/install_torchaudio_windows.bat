@echo off
REM ============================================================================
REM Install TorchAudio for Windows - Whisper School 2.0
REM ============================================================================
REM This script installs PyTorch and TorchAudio with proper dependencies
REM Required for NVIDIA NeMo speaker diarization (Titanet model)
REM
REM Prerequisites:
REM   - Python 3.10 (tested) or 3.11 installed
REM   - Visual C++ Redistributables installed (see INSTALL_WINDOWS.md)
REM   - Virtual environment activated (if using one)
REM ============================================================================

setlocal enabledelayedexpansion

echo.
echo ============================================================================
echo TorchAudio Installation Script for Windows
echo Whisper School 2.0 - NVIDIA NeMo Support
echo ============================================================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH
    echo [INFO] Please install Python 3.10 or 3.11 from https://www.python.org/downloads/
    echo [INFO] Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo [INFO] Detected Python version:
python --version
echo.

REM Check if pip is available
pip --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] pip is not installed or not in PATH
    echo [INFO] Please install pip or reinstall Python with pip included
    pause
    exit /b 1
)

echo [INFO] Detected pip version:
pip --version
echo.

REM Ask user for installation type
echo [INFO] Installation options:
echo   1. GPU (CUDA 11.8) - Recommended if you have an NVIDIA GPU
echo   2. CPU only - Use if you don't have a GPU or have GPU issues
echo.
set /p INSTALL_TYPE="Select installation type (1 or 2, default=1): "

if "%INSTALL_TYPE%"=="" set INSTALL_TYPE=1
if "%INSTALL_TYPE%"=="2" goto CPU_ONLY
goto GPU_INSTALL

:GPU_INSTALL
echo.
echo ============================================================================
echo STEP 1: Uninstalling existing PyTorch and TorchAudio
echo ============================================================================
echo [INFO] This may take a minute...
pip uninstall torch torchaudio -y >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Some packages may not have been installed, continuing...
)
echo [OK] Existing packages removed (if any)
echo.

echo ============================================================================
echo STEP 2: Installing PyTorch and TorchAudio with CUDA 11.8 support
echo ============================================================================
echo [INFO] Downloading from PyTorch official repository...
echo [INFO] This may take several minutes depending on your internet connection...
echo.
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Installation failed!
    echo [INFO] This could be due to:
    echo   - Network connectivity issues
    echo   - Incompatible Python version - try Python 3.10 or 3.11
    echo   - Missing Visual C++ Redistributables
    echo.
    echo [INFO] Try installing CPU-only version instead ^(option 2^)
    pause
    exit /b 1
)
echo [OK] PyTorch and TorchAudio installed successfully
echo.
goto VERIFY

:CPU_ONLY
echo.
echo ============================================================================
echo STEP 1: Uninstalling existing PyTorch and TorchAudio
echo ============================================================================
echo [INFO] This may take a minute...
pip uninstall torch torchaudio -y >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Some packages may not have been installed, continuing...
)
echo [OK] Existing packages removed (if any)
echo.

echo ============================================================================
echo STEP 2: Installing PyTorch and TorchAudio (CPU-only)
echo ============================================================================
echo [INFO] Downloading CPU-only version...
echo [INFO] This may take several minutes depending on your internet connection...
echo.
pip install torch torchaudio
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Installation failed!
    echo [INFO] This could be due to:
    echo   - Network connectivity issues
    echo   - Incompatible Python version - try Python 3.10 or 3.11
    echo   - Missing Visual C++ Redistributables
    echo.
    pause
    exit /b 1
)
echo [OK] PyTorch and TorchAudio installed successfully
echo.

:VERIFY
echo ============================================================================
echo STEP 3: Verifying Installation
echo ============================================================================
echo [INFO] Testing PyTorch and TorchAudio imports...
python -c "import torch; import torchaudio; print('[SUCCESS] PyTorch version:', torch.__version__); print('[SUCCESS] TorchAudio version:', torchaudio.__version__); print('[INFO] CUDA available:', torch.cuda.is_available()); print('[INFO] CUDA device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Verification failed! PyTorch or TorchAudio could not be imported.
    echo.
    echo [INFO] Common solutions:
    echo   1. Install Visual C++ Redistributables:
    echo      Download from: https://aka.ms/vs/17/release/vc_redist.x64.exe
    echo      Install and restart your terminal, then run this script again
    echo.
    echo   2. Check Python version compatibility:
    echo      python --version
    echo      Should be Python 3.10 or 3.11
    echo.
    echo   3. Verify you're in the correct virtual environment ^(if using one^):
    echo      Check that ^(.venv^) appears in your prompt
    echo.
    echo   4. Try reinstalling with different options:
    echo      pip uninstall torch torchaudio -y
    echo      pip install torch torchaudio
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo Installation Complete
echo ============================================================================
echo [SUCCESS] PyTorch and TorchAudio are installed and working correctly
echo.

REM Check CUDA availability
python -c "import torch; cuda_available = torch.cuda.is_available(); exit(0 if cuda_available else 1)" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [INFO] CUDA is available - GPU acceleration enabled
    python -c "import torch; print('[INFO] CUDA device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
) else (
    echo [INFO] CUDA is not available - Using CPU mode ^(slower but functional^)
    echo [INFO] If you have an NVIDIA GPU, ensure CUDA drivers are installed
)

echo.
echo ============================================================================
echo Next Steps
echo ============================================================================
echo [INFO] To complete Whisper School 2.0 installation:
echo   1. Install NVIDIA NeMo toolkit:
echo      pip install "nemo_toolkit[asr]>=1.20.0"
echo.
echo   2. Install remaining dependencies:
echo      pip install -r requirements.txt
echo.
echo   3. Verify NeMo installation:
echo      python -c "import nemo; from nemo.collections.asr.models import ASRModel; print('NeMo installed successfully')"
echo.
echo [INFO] For detailed installation instructions, see INSTALL_WINDOWS.md
echo.

REM Ask if user wants to install NeMo now
set /p INSTALL_NEMO="Would you like to install NeMo toolkit now? (y/n, default=n): "
if /i "%INSTALL_NEMO%"=="y" (
    echo.
    echo ============================================================================
    echo Installing NVIDIA NeMo Toolkit
    echo ============================================================================
    echo [INFO] This will install the NeMo ASR collection, which provides the TitaNet speaker embeddings
    echo [INFO] Speech recognition itself uses Faster-Whisper, installed from requirements.txt
    echo [INFO] This may take 10-20 minutes depending on your internet connection...
    echo.
    pip install "nemo_toolkit[asr]>=1.20.0"
    if %ERRORLEVEL% EQU 0 (
        echo.
        echo [SUCCESS] NeMo toolkit installed successfully
        echo.
        echo [INFO] Verifying NeMo installation...
        python -c "import nemo; from nemo.collections.asr.models import ASRModel; from nemo.collections.asr.models import EncDecSpeakerLabelModel; print('[SUCCESS] NeMo ASR and Titanet speaker model available')"
        if %ERRORLEVEL% EQU 0 (
            echo.
            echo [SUCCESS] NeMo installation verified!
            echo [INFO] You can now run Whisper School 2.0 scripts
        ) else (
            echo.
            echo [WARNING] NeMo installed but some models may not be available
            echo [INFO] This is normal on first install - models will download on first use
        )
    ) else (
        echo.
        echo [ERROR] NeMo installation failed
        echo [INFO] You can install it manually later with: pip install "nemo_toolkit[asr]>=1.20.0"
        echo [INFO] See INSTALL_WINDOWS.md for troubleshooting
    )
)

echo.
echo ============================================================================
echo Installation Summary
echo ============================================================================
python -c "import torch; import torchaudio; print('[OK] PyTorch:', torch.__version__); print('[OK] TorchAudio:', torchaudio.__version__); print('[OK] CUDA available:', torch.cuda.is_available())" 2>nul
python -c "import nemo; print('[OK] NeMo: Installed')" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [INFO] NeMo: Not installed - run: pip install "nemo_toolkit[asr]>=1.20.0"
)

echo.
echo [INFO] Installation script completed
echo [INFO] For more information, see README.md and INSTALL_WINDOWS.md
echo.
pause
