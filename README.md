# HardSub Extractor

Lightweight **Python + `uv`** desktop tool to extract hardcoded **Chinese (Simplified & Traditional)** subtitles from long videos (**7 min to 1+ hour**) smoothly on low-performance computers using **RapidOCR** and **PySide6 (Qt6)** (for crisp Simplified & Traditional Chinese font rendering via HarfBuzz/Fontconfig).

## Features
- **Interactive ROI Selection**: Scrub any frame and drag/resize the exact subtitle region to extract.
- **Fast on Low-End CPUs**:
  - Streams video sequentially (low RAM usage).
  - Skips non-sampled frames with `cap.grab()` without full decoding.
  - Two-stage grayscale diff skips RapidOCR whenever the subtitle strip hasn't changed (typically 60–80% fewer OCR calls).
  - Optional ROI height downscaling (`96 / 128 / 160 px`) and disk-backed cropped thumbnails only for OCR'd frames.
  - Pause, Resume, Stop, and automatic JSON checkpoint saving every 30s.
- **Chinese (Simplified & Traditional) Support**:
  - RapidOCR PP-OCR models run CPU-only ONNX inference.
  - Script mode toggle via OpenCC: `Auto`, `Force Simplified (t2s)`, `Convert to Traditional (s2t)`.
  - Optional custom ONNX recognition model & dictionary keys picker (e.g. for native Traditional Chinese weights).
- **Timestamped Review & User Approval**:
  - Flags low-confidence detections, noisy/symbol-only text, very short flickers, and borderline frame transitions as **Needs Review**.
  - Filter to **Needs Review Only**, inspect the cropped frame thumbnail right beside the editable text box, and click **Approve & Next** or **Ignore / Delete**.
- **Export**:
  - **SRT** (`HH:MM:SS,mmm --> HH:MM:SS,mmm`, UTF-8)
  - **TXT** (plain lines, with a toggle for `[HH:MM:SS] text` timestamps)
  - **Session JSON** save/load to review long extractions later.

## Quick Start

```bash
cd "/home/me1e/Desktop/Project/HardSub Extractor"
uv run python run.py
```

Or run as a module:

```bash
uv run python -m hardsub_extractor
```

## Running Tests

```bash
uv run pytest
```

## Tips for 1-Hour Videos on Low-End Computers
- Keep **Sampling FPS** at `1.5`–`2.0` (raise to `3.0+` only for very fast-talking subtitles).
- Keep **Sensitivity** around `12`–`16` (max `20`; lower skips more frames on weak CPUs, higher catches tiny changes).
- Keep the **green subtitle box** tight around the subtitle line (smaller box = faster OCR & better accuracy).
- Use **Save Session** if you want to close the app and finish approving `"To check"` lines later.
