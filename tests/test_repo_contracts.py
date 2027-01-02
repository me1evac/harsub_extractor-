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


def test_no_unstructured_agent_markdown_sprawl() -> None:
    """Keep unstructured markdown out of the repo; enforce rules via code/tests instead."""
    forbidden_names = {
        "AGENTS.md",
        "CLAUDE.md",
        "CODEX.md",
        "ARCHITECTURE.md",
        "SPEC.md",
        ".cursorrules",
        ".windsurfrules",
    }
    for name in forbidden_names:
        assert not (_REPO_ROOT / name).exists(), (
            f"Unstructured agent doc '{name}' is disallowed; encode invariants in tests/lints."
        )
    readme = _REPO_ROOT / "README.md"
    assert readme.exists()
    assert len(readme.read_bytes()) <= 3000, (
        "README.md exceeded 3000 bytes; keep human quickstart concise and put rules in code."
    )


def test_cpp_strict_coding_standard_static_analysis_and_fuzzer() -> None:
    """Enforce strict C++20 compiler flags, GCC -fanalyzer, and native fuzzer."""
    import shutil
    import subprocess

    build_ps1 = (_REPO_ROOT / "cpp" / "build_native.ps1").read_text(encoding="utf-8")
    check_ps1 = (_REPO_ROOT / "cpp" / "check_native.ps1").read_text(encoding="utf-8")

    required_flags = (
        "-std=c++20",
        "-D_GLIBCXX_ASSERTIONS",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-Wshadow",
        "-Wconversion",
        "-Wsign-conversion",
        "-Wnull-dereference",
        "-Wold-style-cast",
        "-Wcast-qual",
        "-Wformat=2",
    )
    for flag in required_flags:
        assert flag in build_ps1, f"build_native.ps1 missing strict flag: {flag}"
        assert flag in check_ps1, f"check_native.ps1 missing strict flag: {flag}"
    assert "-fanalyzer" in check_ps1, "check_native.ps1 must run GCC -fanalyzer static analysis"
    assert "fuzz_native.cpp" in check_ps1, "check_native.ps1 must compile and run fuzz_native.cpp"

    compiler = Path(r"D:\Code\C_test_version\MinGW\bin\g++.exe")
    if not compiler.exists():
        which_gpp = shutil.which("g++")
        compiler = Path(which_gpp) if which_gpp else Path("")
    if not compiler or not compiler.is_file():
        return

    cache_dir = _REPO_ROOT / ".hardsub_cache" / "cpp_check"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fuzz_exe = cache_dir / "fuzz_native.exe"
    dll_path = _REPO_ROOT / "src" / "hardsub_extractor" / "bin" / "hardsub_native.dll"
    assert dll_path.is_file(), "hardsub_native.dll must be built and up to date"

    # Verify strict static analysis cleanly compiles every cpp/*.cpp file without warnings.
    for cpp_file in sorted((_REPO_ROOT / "cpp").glob("*.cpp")):
        res = subprocess.run(
            [str(compiler), "-O2", *required_flags, "-fanalyzer", "-fsyntax-only", str(cpp_file)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"Static analysis failed for {cpp_file.name}:\n{res.stderr}"

    # Verify prebuilt or freshly compiled fuzzer passes all 3,000+ iterations.
    fuzz_src = _REPO_ROOT / "cpp" / "fuzz_native.cpp"
    if not fuzz_exe.exists() or fuzz_src.stat().st_mtime > fuzz_exe.stat().st_mtime:
        comp = subprocess.run(
            [
                str(compiler),
                "-O2",
                *required_flags,
                str(fuzz_src),
                str(dll_path),
                "-o",
                str(fuzz_exe),
                "-static-libgcc",
                "-static-libstdc++",
                "-Wl,-Bstatic",
                "-lwinpthread",
                "-Wl,-Bdynamic",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert comp.returncode == 0, f"Fuzzer compile failed:\n{comp.stderr}"

    import os

    env = os.environ.copy()
    env["PATH"] = f"{dll_path.parent};{env.get('PATH', '')}"
    run_res = subprocess.run([str(fuzz_exe)], capture_output=True, text=True, env=env, timeout=30)
    assert run_res.returncode == 0, f"Fuzzer run failed:\n{run_res.stdout}\n{run_res.stderr}"
    assert "PASSED" in run_res.stdout
