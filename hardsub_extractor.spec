# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for standalone Windows x64 HardSubExtractor.exe."""

import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

block_cipher = None

project_dir = os.path.abspath(SPECPATH)
src_dir = os.path.join(project_dir, "src")

datas = [
    (os.path.join(project_dir, "locales"), "locales"),
    (os.path.join(project_dir, "Plugs-In"), "Plugs-In"),
    (os.path.join(src_dir, "capcut_tts_api", "Voice.json"), "capcut_tts_api"),
]
configs_local = os.path.join(project_dir, "configs")
if os.path.isdir(configs_local):
    datas.append((configs_local, "configs"))
datas += collect_data_files("rapidocr_onnxruntime")
datas += collect_data_files("opencc")
datas += collect_data_files("onnxruntime")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")
native_dll_local = os.path.join(src_dir, "hardsub_extractor", "bin", "hardsub_native.dll")
if os.path.isfile(native_dll_local):
    binaries.append((native_dll_local, "hardsub_extractor/bin"))

hiddenimports = [
    "hardsub_extractor",
    "hardsub_extractor.effect_plugins",
    "hardsub_extractor.gui.app",
    "hardsub_extractor.gui.editor_tab",
    "hardsub_extractor.gui.export_dialog",
    "hardsub_extractor.gui.roi_canvas",
    "hardsub_extractor.gui.translate_dialog",
    "hardsub_extractor.gui.tts_dialog",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "hardsub_extractor.i18n",
    "hardsub_extractor.models",
    "hardsub_extractor.native_bridge",
    "hardsub_extractor.ocr_engine",
    "hardsub_extractor.pipeline",
    "hardsub_extractor.postprocess",
    "hardsub_extractor.preprocessing",
    "hardsub_extractor.translator",
    "hardsub_extractor.tts_sync",
    "hardsub_extractor.video_editor",
    "hardsub_extractor.exporters",
    "capcut_tts_api",
    "capcut_tts_api.action",
    "capcut_tts_api.client",
    "capcut_tts_api.config",
    "capcut_tts_api.exceptions",
    "capcut_tts_api.models",
    "capcut_tts_api.signer",
    "capcut_tts_api.timeline",
    "capcut_tts_api.uploader",
    "requests",
    "certifi",
    "rapidocr_onnxruntime",
    "onnxruntime",
    "onnxruntime.capi._pybind_state",
    "opencc",
    "rapidfuzz",
    "rapidfuzz.fuzz",
    "concurrent.futures",
    "cv2",
    "PIL",
    "PIL.Image",
    "yaml",
    "pyclipper",
    "shapely",
]

excludes = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtSql",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtDesigner",
    "PySide6.QtTest",
    "PySide6.QtHelp",
    "PySide6.QtCharts",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
]

a = Analysis(
    [os.path.join(project_dir, "run.py")],
    pathex=[src_dir],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="HardSubExtractor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="HardSubExtractor",
)
