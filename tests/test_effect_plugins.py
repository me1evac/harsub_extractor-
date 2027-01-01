"""Tests for dynamic Plugs-In/*.py effect discovery, rendering, export, and Ghost UI."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from hardsub_extractor.effect_plugins import (
    discover_effect_plugins,
    get_effect_plugins,
    get_plugins_dir,
    refresh_effect_plugins,
)
from hardsub_extractor.gui.app import HardSubApp
from hardsub_extractor.video_editor import (
    BlurMask,
    ExportSettings,
    VideoEditorProject,
    build_ffmpeg_export_command,
    render_masks_on_frame,
)


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_discover_bundled_gaussian_blur_plugin() -> None:
    pdir = get_plugins_dir()
    assert pdir.name == "Plugs-In"
    assert (pdir / "gaussian_blur.py").is_file()

    plugins = refresh_effect_plugins()
    assert "gaussian_blur" in plugins
    gb = plugins["gaussian_blur"]
    assert gb.name == "Gaussian Blur"

    frame = np.zeros((100, 160, 3), dtype=np.uint8)
    frame[40:60, 40:120] = 240
    mask = BlurMask(x=0.2, y=0.3, w=0.6, h=0.4, has_blur=True, effect_id="gaussian_blur")
    out = render_masks_on_frame(frame, [mask], 0)
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_custom_plugin_autoscan_skips_invalid_and_builds_ffmpeg(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "Plugs-In"
    plugins_dir.mkdir()

    # Valid custom effect plugin
    (plugins_dir / "invert_demo.py").write_text(
        (
            "EFFECT_ID = 'invert_demo'\n"
            "EFFECT_NAME = 'Invert Demo'\n"
            "EFFECT_CATEGORY = 'Video Effects -> Color'\n"
            "def apply_preview_roi(roi_bgr, mask):\n"
            "    return 255 - roi_bgr\n"
            "def build_ffmpeg_filter(mask):\n"
            "    return 'negate'\n"
        ),
        encoding="utf-8",
    )
    # Invalid plugin missing functions & underscored helper should both be skipped
    (plugins_dir / "broken.py").write_text("EFFECT_ID = 'broken'\n", encoding="utf-8")
    (plugins_dir / "_helper.py").write_text("HELPER = True\n", encoding="utf-8")

    found = discover_effect_plugins(plugins_dir)
    assert list(found.keys()) == ["invert_demo"]

    try:
        refresh_effect_plugins(plugins_dir)
        assert "invert_demo" in get_effect_plugins()

        src_mp4 = tmp_path / "in.mp4"
        src_mp4.write_bytes(b"v")
        proj = VideoEditorProject(
            video_path=str(src_mp4),
            video_width=1280,
            video_height=720,
            masks=[
                BlurMask(
                    x=0.1,
                    y=0.7,
                    w=0.8,
                    h=0.2,
                    has_blur=True,
                    effect_id="invert_demo",
                )
            ],
        )
        cmd = build_ffmpeg_export_command(
            proj,
            ExportSettings(output_path=str(tmp_path / "out.mp4"), encoder="libx264"),
            ffmpeg_bin="ffmpeg",
            resolved_encoder="libx264",
        )
        fc = cmd[cmd.index("-filter_complex") + 1]
        assert ",negate" in fc
    finally:
        refresh_effect_plugins()


def test_editor_effects_ghost_panel_transitions_to_loaded_plugins(
    monkeypatch, tmp_path: Path
) -> None:
    import hardsub_extractor.gui.editor_tab as ed_mod

    app = _get_app()

    win = HardSubApp()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        win._switch_tab("editor")
        ed = win._editor_tab

        # Wait for initial startup scan to settle
        t0 = time.monotonic()
        while ed._effects_stack.currentIndex() == 0 and time.monotonic() - t0 < 2.0:
            app.processEvents()
            time.sleep(0.01)

        assert ed._effects_stack.currentIndex() == 1
        assert ed._effects_list.count() >= 1
        assert ed._effects_list.item(0).data(Qt.ItemDataRole.UserRole) == "gaussian_blur"

        # Simulate slow async reload -> Ghost panel (index 0) is shown while worker runs
        def _slow_refresh(_dir=None):
            time.sleep(0.15)
            return discover_effect_plugins(get_plugins_dir())

        monkeypatch.setattr(ed_mod, "refresh_effect_plugins", _slow_refresh)
        ed.reload_effect_plugins(sync=False)
        assert ed._effects_stack.currentIndex() == 0  # Ghost Effect panel visible immediately

        t1 = time.monotonic()
        while ed._effects_stack.currentIndex() == 0 and time.monotonic() - t1 < 2.0:
            app.processEvents()
            time.sleep(0.01)
        assert ed._effects_stack.currentIndex() == 1

        # Empty mask (no effect yet) cannot access Effect Controls -> switches to Effects tab
        ed._add_mask_rect(0.1, 0.7, 0.8, 0.2)
        empty_id = ed._project.masks[0].mask_id
        assert not ed._project.masks[0].has_blur
        assert not ed._panel_btns[2].isEnabled()
        assert ed._left_stack.currentIndex() == 1

        # Applying gaussian_blur unlocks Effect Controls and renders its plugin-defined controls
        ed._on_timeline_effect_dropped(empty_id, "gaussian_blur")
        assert ed._panel_btns[2].isEnabled()
        assert ed._left_stack.currentIndex() == 2
        assert set(ed._effect_ctrl_map.keys()) == {
            "enabled",
            "blur_sigma",
            "feather",
            "opacity",
            "time_range",
        }
        ed._sl_blur.setValue(22)
        assert ed._project.masks[0].blur_sigma == 22.0
    finally:
        win.close()
