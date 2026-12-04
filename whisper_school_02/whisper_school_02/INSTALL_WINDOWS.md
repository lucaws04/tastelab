# Windows Installation Guide

Complete installation guide for Whisper School 2.0 on Windows, including NVIDIA NeMo toolkit and all dependencies.

---

## Prerequisites

### System Requirements
- Windows 10 or later (64-bit)
- Python 3.10 (tested) or 3.11
- At least 8GB RAM (16GB+ recommended)
- ~10GB free disk space for models and dependencies
- NVIDIA GPU with CUDA support (optional; only the summarization and emotion models use it, transcription and speaker diarization run on CPU)

### Required Software

1. **Python 3.10 (tested) or 3.11**
   - Download from: https://www.python.org/downloads/
   - During installation, check "Add Python to PATH"
   - Verify installation: `python --version`

2. **Visual C++ Redistributables (REQUIRED)**
   - Download from: https://aka.ms/vs/17/release/vc_redist.x64.exe
   - Install and restart your terminal/PowerShell
   - This is required for torchaudio native libraries to load

3. **FFmpeg (for audio/video processing)**
   - Download from: https://ffmpeg.org/download.html
   - Extract and add to PATH, or use: `choco install ffmpeg` (Chocolatey)
   - Verify: `ffmpeg -version`

4. **Git (optional, for cloning repository)**
   - Download from: https://git-scm.com/download/win

---

## Installation Steps

### Step 1: Create Virtual Environment

Open PowerShell or Command Prompt and navigate to the project directory:

```powershell
cd C:\Users\YourName\Desktop\whisper_school_02\whisper_school_02
python -m venv .venv
```

Activate the virtual environment:

```powershell
.venv\Scripts\activate
```

You should see `(.venv)` in your prompt.

---

### Step 2: Install PyTorch and TorchAudio (with CUDA Support)

For GPU acceleration of the summarization and emotion models (transcription and speaker diarization always run on CPU):

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

For CPU-only installation (no GPU):

```powershell
pip install torch torchaudio
```

**Note**: PyTorch and TorchAudio versions must match. The `--index-url` flag ensures compatibility.

Verify installation:

```powershell
python -c "import torch; import torchaudio; print(f'PyTorch: {torch.__version__}'); print(f'TorchAudio: {torchaudio.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

If you see errors about `libtorchaudio.pyd` not loading, see Troubleshooting section below.

---

### Step 3: Install NVIDIA NeMo Toolkit

The NeMo toolkit provides the Titanet speaker embedding model used for speaker diarization. Speech recognition (transcription) is done by Faster-Whisper, which is installed in Step 4.

Install with the ASR collection:

```powershell
pip install "nemo_toolkit[asr]>=1.20.0"
```

This will install:
- NeMo ASR collection (provides the speaker model classes; transcription itself uses Faster-Whisper)
- NeMo Titanet speaker model for diarization
- All required NeMo dependencies (omegaconf, hydra-core, pytorch-lightning, librosa, etc.)

**Important**: The `[asr]` extra is required; it includes the Titanet speaker model (`EncDecSpeakerLabelModel`).

**Installation Time**: This step may take 10-20 minutes as it downloads and installs many dependencies.

Verify NeMo installation:

```powershell
python -c "import nemo; from nemo.collections.asr.models import ASRModel; from nemo.collections.asr.models import EncDecSpeakerLabelModel; print('NeMo installed successfully')"
```

If you see import errors, see Troubleshooting section below.

---

### Step 4: Install Remaining Dependencies

Install all other required packages:

```powershell
pip install -r requirements.txt
```

This will install:
- Faster-Whisper (speech recognition with word-level timestamps)
- Transformers and Sentence-Transformers (for summarization)
- Scikit-learn (for K-means clustering)
- yt-dlp (for YouTube downloads)
- And all other dependencies

---

### Step 5: Verify Complete Installation

Run a comprehensive verification:

```powershell
python -c "
import torch
import torchaudio
import nemo
from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.models import EncDecSpeakerLabelModel
from faster_whisper import WhisperModel
from transformers import pipeline
from sklearn.cluster import KMeans
print('All dependencies installed successfully!')
print(f'PyTorch: {torch.__version__}')
print(f'TorchAudio: {torchaudio.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
"
```

If all imports succeed, installation is complete.

---

## Troubleshooting

### Error: "Could not load libtorchaudio.pyd"

**Cause**: Native torchaudio library failed to load. This is usually due to:
1. Missing Visual C++ Redistributables
2. Mismatched PyTorch/TorchAudio versions
3. Incompatible CUDA version

**Solutions**:

1. **Install Visual C++ Redistributables** (most common fix):
   - Download: https://aka.ms/vs/17/release/vc_redist.x64.exe
   - Install and restart PowerShell/terminal
   - Verify: `python -c "import torchaudio; print('OK')"`

2. **Reinstall PyTorch and TorchAudio with matching versions**:
   ```powershell
   pip uninstall torch torchaudio -y
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Check Python version compatibility**:
   - Python 3.10 (tested) or 3.11 recommended
   - Python 3.12+ may have compatibility issues
   - Verify: `python --version`

4. **Use CPU-only version if GPU causes issues**:
   ```powershell
   pip uninstall torch torchaudio -y
   pip install torch torchaudio
   ```

### Error: "No module named 'nemo'"

**Cause**: NeMo toolkit is not installed or not in the correct environment.

**Solutions**:

1. **Verify you're in the virtual environment**:
   ```powershell
   # You should see (.venv) in your prompt
   # If not, activate it:
   .venv\Scripts\activate
   ```

2. **Install NeMo toolkit**:
   ```powershell
   pip install "nemo_toolkit[asr]>=1.20.0"
   ```

3. **Check installation location**:
   ```powershell
   pip show nemo_toolkit
   python -c "import sys; print(sys.executable)"  # Should point to .venv
   ```

### Error: "No module named 'nv_one_logger'"

**Cause**: This is an internal NeMo dependency that should be automatically handled by the code.

**Solutions**:

1. **Update to latest version of transcribe_files.py**:
   - The script includes a workaround for this missing dependency
   - If you still see this error, check that the `nv_one_logger` stub code is present near the top of `transcribe_files.py`

2. **Reinstall NeMo toolkit**:
   ```powershell
   pip uninstall nemo_toolkit -y
   pip install "nemo_toolkit[asr]>=1.20.0"
   ```

### Error: "NeMo speaker models not available"

**Cause**: Titanet speaker model failed to load. This can be due to:
1. Incomplete NeMo installation
2. Missing NeMo dependencies
3. Network issues during model download

**Solutions**:

1. **Verify complete NeMo installation**:
   ```powershell
   pip install "nemo_toolkit[asr]>=1.20.0"
   pip install "omegaconf>=2.3.0" "hydra-core>=1.3.0" "pytorch-lightning>=2.0.0"
   ```

2. **Install missing NeMo dependencies manually** (if needed):
   ```powershell
   pip install lhotse einops kaldialign pyannote.core pyannote.audio
   pip install braceexpand webdataset jiwer editdistance ipython
   pip install fiddle cloudpickle
   ```

3. **Check internet connection for model download**:
   - NeMo models are downloaded automatically on first use
   - Ensure you have internet connection
   - Check firewall/antivirus settings

4. **Verify model import**:
   ```powershell
   python -c "from nemo.collections.asr.models import EncDecSpeakerLabelModel; print('Titanet model available')"
   ```

### Error: "CUDA out of memory"

**Cause**: GPU memory is insufficient for the model.

**Solutions**:

1. **Use CPU mode**:
   - Transcription (Faster-Whisper) and speaker diarization (Titanet) already run on CPU
   - Only the summarization and emotion models use the GPU when CUDA is available (no automatic CPU fallback); modify `summarize_transcript.py` to run them on CPU if needed

2. **Reduce batch size** (if modifying code):
   - Change `batch_size=1` in model calls
   - This is already set to minimum in the default code

### Error: "Failed to import transformers" or similar

**Cause**: Missing dependency from requirements.txt.

**Solutions**:

1. **Reinstall all requirements**:
   ```powershell
   pip install -r requirements.txt --upgrade
   ```

2. **Install missing package manually**:
   ```powershell
   pip install "transformers>=4.30.0"
   ```

### Installation Hangs or Takes Too Long

**Cause**: Large package downloads or dependency conflicts.

**Solutions**:

1. **Upgrade pip and setuptools**:
   ```powershell
   python -m pip install --upgrade pip setuptools wheel
   ```

2. **Install in stages**:
   ```powershell
   # Stage 1: PyTorch
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
   
   # Stage 2: NeMo
   pip install "nemo_toolkit[asr]>=1.20.0"
   
   # Stage 3: Other dependencies
   pip install -r requirements.txt
   ```

3. **Use faster pip mirror** (if available):
   ```powershell
   pip install -r requirements.txt -i https://pypi.org/simple
   ```

---

## Alternative Installation: Using Batch Script

A batch script is provided for easier installation: `install_torchaudio_windows.bat`

**Usage**:
```powershell
.venv\Scripts\activate
.\install_torchaudio_windows.bat
```

This script will:
1. Uninstall existing torch/torchaudio
2. Install PyTorch with CUDA support
3. Verify installation

**Note**: The script offers to install NeMo at the end; otherwise install NeMo and the other dependencies manually:
```powershell
pip install "nemo_toolkit[asr]>=1.20.0"
pip install -r requirements.txt
```

---

## Post-Installation Verification

After installation, run a test transcription:

```powershell
# Activate virtual environment
.venv\Scripts\activate

# Test with a sample file
python transcribe_files.py
```

If the script runs without import errors, installation is successful.

**Expected Output**:
- No import errors
- A prompt for the file path or YouTube URL, then for the number of speakers
- Model loading messages (Faster-Whisper large-v3, Titanet speaker model) and transcription progress

---

## Common Issues Summary

| Error | Cause | Solution |
|-------|-------|----------|
| `libtorchaudio.pyd` not loading | Missing VC++ Redistributables | Install VC++ Redistributables |
| `No module named 'nemo'` | NeMo not installed | `pip install "nemo_toolkit[asr]"` |
| `No module named 'nv_one_logger'` | Internal NeMo dependency | Should be handled by code, update script |
| CUDA out of memory | GPU memory insufficient | Transcription runs on CPU; see "CUDA out of memory" above |
| Installation hangs | Large downloads | Install in stages |
| Import errors | Wrong environment | Activate virtual environment |

---

## Getting Help

If you encounter issues not covered in this guide:

1. Check the console output for specific error messages
2. Verify all prerequisites are installed (Python, VC++ Redistributables, FFmpeg)
3. Ensure you're in the correct virtual environment
4. Try a clean reinstall:
   ```powershell
   python -m venv .venv --clear
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

---

## Additional Resources

- **NVIDIA NeMo Documentation**: https://docs.nvidia.com/deeplearning/nemo/
- **PyTorch Installation Guide**: https://pytorch.org/get-started/locally/
- **Visual C++ Redistributables**: https://aka.ms/vs/17/release/vc_redist.x64.exe
- **FFmpeg Windows Builds**: https://ffmpeg.org/download.html

---

**Copyright (c) 2026 Jeremy van Gorp**  
**Licensed under the MIT License. See LICENSE for details.**

Last updated: 2025-01-07