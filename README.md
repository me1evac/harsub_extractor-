# HardSub Extractor

Lightweight **Python + `uv`** desktop tool to extract hardcoded **Chinese (Simplified & Traditional)** subtitles from long videos (**7 min to 1+ hour**) smoothly on low-performance computers using **RapidOCR**, **ONNX Runtime (DirectML / CPU)**, **FFmpeg**, and **PySide6 (Qt6)**.

## Key Features
- **Interactive ROI Selection**: Scrub any frame and drag/resize the exact subtitle region to extract.
- **Enhance Decoding (Cross-Vendor GPU Acceleration)**:
  - **Windows GPU Video Decode**: Uses FFmpeg `D3D11VA` (`-hwaccel_output_format d3d11`) to keep frames on the GPU until after FPS sampling (much faster and lighter on CPU). Supports `VA-API` on Linux and `VideoToolbox` on macOS.
  - **Windows GPU OCR**: Uses `onnxruntime-directml` across **Intel, AMD, and NVIDIA** GPUs with strict provider verification (`session.get_providers()` + dummy inference test).
  - **Per-Model Fallback & Speed Auto-Guard**: Tests detection (`det`) and recognition (`rec`) independently; automatically keeps a model on CPU if DirectML is unavailable or slower on older integrated GPUs (e.g. Intel HD 620).
  - Remembers your preference in `.hardsub_cache/settings.json` and quietly re-verifies on startup.
- **Optimize Mode (Eco / Balanced / Turbo)**:
  - Separate toggle with auto-selected worker count:
    - **Eco**: `1` worker — low CPU/RAM footprint, keeps laptops cool and responsive.
    - **Balanced** *(default)*: Auto `1–2` workers based on hardware.
    - **Turbo**: `2–4` workers for long videos on stronger CPUs/GPUs (safely capped when using single-decoder iGPUs).
  - **Smart Short-Video Fast Path**: Videos under **3 minutes** automatically run single-stream (no chunk/overlap overhead).
  - **Hybrid Smart Chunking**: Long videos (≥ 3 min) split into equal chunks with `2.5s` trailing overlap, parallel decode/mask workers, a shared OCR pool (`2× t=1` workers in Optimize Mode), per-chunk checkpoints in `.hardsub_cache/chunks/`, and fuzzy boundary deduplication.
- **Two-Pass PP-OCRv5 Chinese Accuracy**:
  - **Pass 1 (Fast)**: Uses `PP-OCRv5_mobile_rec.onnx` with an **18,383-character dictionary** (Simplified & Traditional Chinese, including rare characters such as `蝼` missing from PP-OCRv4's 6,625-char dict) and `det_limit_type="max"` (10–20× faster than upscaling short strips).
  - **Pass 2 (Targeted Verify)**: Automatically re-verifies only low-confidence final merged segments using `PP-OCRv5_server_rec.onnx` (when placed in `models/`), then coalesces adjacent matching segments.
  - Retries with `12px` replicate border padding if tight vertical crops return empty.
  - Script mode support via OpenCC (`Auto`, `Force Simplified`, `Convert to Traditional`) and optional custom ONNX model/dictionary override.
- **Timestamped Review & Approval**:
  - Flags low-confidence detections, noisy/symbol-only text, very short flickers, and borderline transitions as **To check**.
  - Filter to **To check** only, inspect the cropped frame thumbnail beside the editable text box, and click **Approve & next** or **Delete**.
- **Export & Sessions**:
  - **SRT** (`HH:MM:SS,mmm --> HH:MM:SS,mmm`, UTF-8)
  - **TXT** (plain lines, with optional `[HH:MM:SS]` timestamps)
  - **Session JSON** save/load (plus automatic checkpointing during long runs)
  - Editable English (`locales/en.json`) and Vietnamese (`locales/vi.json`) UI translations.

---

## How to Run

### Prerequisites
- **[uv](https://docs.astral.sh/uv/)** installed
- **Python 3.12** (managed automatically by `uv`; required for `onnxruntime-directml` wheels)
- *(Optional, recommended)* **FFmpeg** in `bin/ffmpeg.exe` (or on `PATH`) for fast pipe & GPU hardware decode. Without FFmpeg, the app falls back to OpenCV CPU decoding.
- *(Optional, recommended)* **PP-OCRv5 models** in `models/` (gitignored):
  - `models/PP-OCRv5_mobile_rec.onnx` (~16 MB)
  - `models/PP-OCRv5_server_rec.onnx` (~81 MB, for Pass 2 targeted verification)
  - `models/ppocrv5_dict.txt` (18,383-char dictionary from `PaddlePaddle/PP-OCRv5_mobile_rec_onnx`'s `inference.yml`)

### Standard Run (`uv`)
```bash
uv sync
uv run python run.py
```

Or run as a module:
```bash
uv run python -m hardsub_extractor
```

### Self-Contained Run on Windows (Keep Everything Off `C:` Drive)
To store Python 3.12, `uv` caches, and temp files strictly inside the project directory:
```powershell
New-Item -ItemType Directory -Force -Path ".uv\python", ".uv\cache", ".uv\tmp" | Out-Null
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv\python"
$env:UV_CACHE_DIR = "$PWD\.uv\cache"
$env:UV_PYTHON_INSTALL_BIN = "0"
$env:UV_PYTHON_INSTALL_REGISTRY = "0"
$env:TEMP = "$PWD\.uv\tmp"
$env:TMP = "$PWD\.uv\tmp"

uv sync
.\.venv\Scripts\python.exe run.py
```

On subsequent launches:
```powershell
$env:TEMP = "$PWD\.uv\tmp"; $env:TMP = "$PWD\.uv\tmp"
.\.venv\Scripts\python.exe run.py
```

### Running Tests
```bash
uv run pytest
```
*(Or `.\.venv\Scripts\pytest.exe` when using the local-only setup.)*

---

## Building Guide (Standalone Windows Production App)

The repo includes a PyInstaller one-folder (`onedir`) spec ([hardsub_extractor.spec](hardsub_extractor.spec)) that produces a portable folder with instant startup (no unpacking to `%TEMP%`).

### 1. Install PyInstaller
```powershell
uv pip install --python .\.venv\Scripts\python.exe pyinstaller
```

### 2. Build the Production Bundle
```powershell
$env:PYINSTALLER_CONFIG_DIR = "$PWD\.uv\pyinstaller_cache"
$env:TEMP = "$PWD\.uv\tmp"
$env:TMP = "$PWD\.uv\tmp"

.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean `
  --workpath ".uv\pyinstaller_build" `
  --distpath ".uv\pyinstaller_dist" `
  hardsub_extractor.spec
```

### 3. Assemble the Final Export Folder
Copy the built app plus runtime assets into your export directory (e.g., `..\export`):
```powershell
$exportDir = "..\export"
New-Item -ItemType Directory -Force -Path $exportDir | Out-Null
Copy-Item ".uv\pyinstaller_dist\HardSubExtractor\*" $exportDir -Recurse -Force
Copy-Item "bin\ffmpeg.exe" "$exportDir\ffmpeg.exe" -Force
Copy-Item "models" "$exportDir\models" -Recurse -Force
Copy-Item "locales" "$exportDir\locales" -Recurse -Force
Copy-Item "configs" "$exportDir\configs" -Recurse -Force
```

Your resulting production folder will contain:
- `HardSubExtractor.exe` — main executable
- `ffmpeg.exe` — bundled FFmpeg with hardware-decode support
- `models\` — PP-OCRv5 ONNX models & dictionary
- `locales\` — editable `en.json` and `vi.json`
- `configs\` — editable `typo_map.json` (OCR typo corrections)
- `_internal\` — Python runtime, PySide6, OpenCV, ONNX Runtime DirectML (`DirectML.dll`), RapidOCR, OpenCC, RapidFuzz

Zip or copy that entire folder to run on any Windows 10/11 PC without installing Python, FFmpeg, or any libraries.

---

## Tips for Long Videos on Low-End Computers
- Enable **Enhance Decoding** to offload video decoding to your GPU (`D3D11VA`) and automatically use **DirectML** OCR when it is faster than CPU.
- Enable **Optimize Mode** (**Balanced** or **Turbo**) for videos longer than 3 minutes.
- Keep **Sampling FPS** at `1.5`–`2.0` (raise to `3.0+` only for very fast subtitles).
- Draw the **green subtitle box** tightly around the subtitle line (smaller box = faster OCR & fewer false triggers from moving backgrounds).
- Use **Session → Save session** if you want to close the app and finish approving `"To check"` lines later.
