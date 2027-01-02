# HardSub Extractor

Desktop subtitle extraction, review, AI translation, TTS sync, and timeline editor for Chinese hardcoded subtitles (PySide6 + FFmpeg + ONNX Runtime + C++20 native core).

## Run (Local / No `C:` Writes)

- **Python**: `3.12` via `uv`
- **FFmpeg**: place `ffmpeg.exe` in `bin/`
- **Models** *(optional, gitignored)*: place `PP-OCRv5_mobile_rec.onnx`, `PP-OCRv5_server_rec.onnx`, and `ppocrv5_dict.txt` in `models/`

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv\python"
$env:UV_CACHE_DIR = "$PWD\.uv\cache"
$env:TEMP = "$PWD\.uv\tmp"; $env:TMP = "$PWD\.uv\tmp"

uv sync
.\.venv\Scripts\python.exe run.py
```

## Build C++ Native Core & Production `.exe`

1. Build & verify C++20 native DLL (`-Werror`, GCC `-fanalyzer`, and 3,000-iter fuzzer):
```powershell
powershell -ExecutionPolicy Bypass -File .\cpp\check_native.ps1
```

2. Bundle portable Windows app via PyInstaller:
```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean `
  --workpath ".hardsub_cache\pyinstaller_build" `
  --distpath ".hardsub_cache\pyinstaller_dist" `
  hardsub_extractor.spec
```

Copy `bin\ffmpeg.exe`, `models\`, `locales\`, `configs\`, and `Plugs-In\` into the output directory if packaging standalone.

## Verification Gates

```powershell
.\.venv\Scripts\ruff.exe check src tests Plugs-In run.py
.\.venv\Scripts\pytest.exe -v
powershell -ExecutionPolicy Bypass -File .\cpp\check_native.ps1
```

## Credits

- **Text-to-Speech**: Built on a fork of [K07VN/capcut-tts-api](https://github.com/K07VN/capcut-tts-api).
