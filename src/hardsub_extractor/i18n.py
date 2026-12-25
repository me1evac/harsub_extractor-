"""Lightweight JSON-based localization loader.

Translation files live in `<project_root>/locales/<lang>.json`.
Users can freely edit `en.json`, `vi.json`, or add new `<lang>.json` files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_locales_dir() -> Path:
    """Return the editable `locales/` directory (supports PyInstaller frozen exe)."""
    import sys

    if getattr(sys, "frozen", False):
        exe_locales = Path(sys.executable).resolve().parent / "locales"
        if exe_locales.exists():
            return exe_locales
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "locales"
            if bundled.exists():
                return bundled
    # src/hardsub_extractor/i18n.py -> project root is 2 parents up
    return Path(__file__).resolve().parents[2] / "locales"


class Translator:
    """Loads JSON translations with English fallback for any missing keys."""

    def __init__(self, lang: str = "en", locales_dir: Path | None = None) -> None:
        self.locales_dir = locales_dir or get_locales_dir()
        self._fallback: dict[str, str] = self._load_file("en")
        self._lang = lang
        self._strings: dict[str, str] = (
            dict(self._fallback) if lang == "en" else self._load_file(lang)
        )

    @property
    def lang(self) -> str:
        return self._lang

    def _load_file(self, lang: str) -> dict[str, str]:
        path = self.locales_dir / f"{lang}.json"
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items()}
        except Exception:
            pass
        return {}

    def available_languages(self) -> list[str]:
        if not self.locales_dir.exists():
            return ["en"]
        langs = sorted(p.stem for p in self.locales_dir.glob("*.json"))
        return langs or ["en"]

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self._strings = dict(self._fallback) if lang == "en" else self._load_file(lang)

    def t(self, key: str, **kwargs: Any) -> str:
        template = self._strings.get(key) or self._fallback.get(key) or key
        if kwargs:
            try:
                return template.format(**kwargs)
            except Exception:
                return template
        return template
