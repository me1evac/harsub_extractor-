"""Executable repository contract tests replacing prose/unstructured invariants."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from hardsub_extractor.models import ExtractionConfig, ScriptMode

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_locales_parity_and_gui_keys_exist() -> None:
    en = json.loads((_REPO_ROOT / "locales" / "en.json").read_text(encoding="utf-8"))
    vi = json.loads((_REPO_ROOT / "locales" / "vi.json").read_text(encoding="utf-8"))
    assert set(en.keys()) == set(vi.keys()), "en.json and vi.json keys drifted out of sync"
    for k, v in en.items():
        assert isinstance(v, str) and v.strip(), f"Empty en.json key: {k}"
    for k, v in vi.items():
        assert isinstance(v, str) and v.strip(), f"Empty vi.json key: {k}"

    # Static AST audit: every literal self._t("...") key in GUI code must exist in both locales.
    app_src = (_REPO_ROOT / "src" / "hardsub_extractor" / "gui" / "app.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(app_src)
    used_keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_t"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            used_keys.add(node.args[0].value)

    missing_en = sorted(used_keys - set(en.keys()))
    missing_vi = sorted(used_keys - set(vi.keys()))
    assert not missing_en, f"Missing keys in en.json: {missing_en}"
    assert not missing_vi, f"Missing keys in vi.json: {missing_vi}"


def test_pyinstaller_spec_covers_all_package_modules() -> None:
    spec_text = (_REPO_ROOT / "hardsub_extractor.spec").read_text(encoding="utf-8")
    hidden_imports = set(re.findall(r'"(hardsub_extractor(?:\.[a-zA-Z0-9_]+)*)"', spec_text))

    pkg_dir = _REPO_ROOT / "src" / "hardsub_extractor"
    discovered: set[str] = set()
    for py_file in pkg_dir.rglob("*.py"):
        if py_file.name in {"__init__.py", "__main__.py"}:
            continue
        rel = py_file.relative_to(_REPO_ROOT / "src").with_suffix("")
        discovered.add(".".join(rel.parts))

    missing = sorted(discovered - hidden_imports)
    assert not missing, f"Modules missing from hardsub_extractor.spec hiddenimports: {missing}"
    assert '"locales"' in spec_text
    assert '"configs"' in spec_text
    assert '"Plugs-In"' in spec_text


def test_configs_json_schemas_valid() -> None:
    for fname in ("typo_map.json", "glossary.json"):
        cfg_path = _REPO_ROOT / "configs" / fname
        assert cfg_path.exists(), f"Missing required config file: {fname}"
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        for k, v in data.items():
            assert isinstance(k, str) and k, f"{fname} keys must be non-empty strings"
            assert isinstance(v, str) and v, f"{fname} values must be non-empty strings"


def test_extraction_config_sanitizes_invalid_enum_and_literal_values() -> None:
    cfg = ExtractionConfig.from_dict(
        {
            "script_mode": "klingon",
            "optimize_profile": "ludicrous",
            "accuracy_mode": "guess",
            "unknown_field": 123,
        }
    )
    assert cfg.script_mode == ScriptMode.AUTO
    assert cfg.optimize_profile == "balanced"
    assert cfg.accuracy_mode == "balanced"
