"""Pure-stdlib Chinese -> Vietnamese AI translation client, verifier, and glossary manager.

Supports Gemini API, ChatGPT API (OpenAI), DeepSeek, and OpenRouter using only Python's
standard library (`urllib.request`, `json`, `ssl`) so exported builds require no extra packages.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exporters import _atomic_write_text
from .models import ApiErrorKind, SubtitleSegment, TranslationProvider

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata and endpoint configuration for a supported cloud AI API."""

    provider: TranslationProvider
    display_name: str
    short_name: str
    default_model: str
    preset_models: tuple[str, ...]
    endpoint_url: str
    wire_format: str  # "gemini" | "openai"


PROVIDER_SPECS: dict[TranslationProvider, ProviderSpec] = {
    TranslationProvider.GEMINI: ProviderSpec(
        provider=TranslationProvider.GEMINI,
        display_name="Gemini API",
        short_name="Gemini",
        default_model="gemini-2.5-flash",
        preset_models=("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.5-pro"),
        endpoint_url="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        wire_format="gemini",
    ),
    TranslationProvider.OPENAI: ProviderSpec(
        provider=TranslationProvider.OPENAI,
        display_name="ChatGPT API",
        short_name="ChatGPT",
        default_model="gpt-4o-mini",
        preset_models=("gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1", "gpt-4o"),
        endpoint_url="https://api.openai.com/v1/chat/completions",
        wire_format="openai",
    ),
    TranslationProvider.DEEPSEEK: ProviderSpec(
        provider=TranslationProvider.DEEPSEEK,
        display_name="DeepSeek",
        short_name="DeepSeek",
        default_model="deepseek-chat",
        preset_models=("deepseek-chat", "deepseek-reasoner"),
        endpoint_url="https://api.deepseek.com/chat/completions",
        wire_format="openai",
    ),
    TranslationProvider.OPENROUTER: ProviderSpec(
        provider=TranslationProvider.OPENROUTER,
        display_name="OpenRouter",
        short_name="OpenRouter",
        default_model="google/gemini-2.5-flash",
        preset_models=(
            "google/gemini-2.5-flash",
            "openai/gpt-4o-mini",
            "deepseek/deepseek-chat-v3-0324:free",
        ),
        endpoint_url="https://openrouter.ai/api/v1/chat/completions",
        wire_format="openai",
    ),
}


@dataclass
class TranslationConfig:
    """User configuration for batch Chinese -> Vietnamese translation."""

    provider: TranslationProvider = TranslationProvider.GEMINI
    model: str = "gemini-2.5-flash"
    api_key: str = ""
    batch_size: int = 20
    context_prev: int = 3
    context_next: int = 2
    max_retries: int = 2
    timeout_sec: float = 45.0


@dataclass
class ApiVerificationResult:
    """Outcome of a live API key & model connectivity check."""

    ok: bool
    provider: TranslationProvider
    model: str
    latency_ms: int
    status_code: int | None
    error_kind: ApiErrorKind
    detail: str
    available_models: list[str] = field(default_factory=list)


@dataclass
class TranslationProgress:
    """Live progress payload emitted per completed batch."""

    done: int
    total: int
    batch_idx: int
    total_batches: int
    failed_indices: list[int] = field(default_factory=list)
    message: str = ""


@dataclass
class TranslationSummary:
    """Final result of translating a batch of segments."""

    translated_count: int
    total_targeted: int
    failed_indices: list[int] = field(default_factory=list)
    aborted_reason: str = ""


# Cached glossary: (path_str, mtime_ns) -> dict[str, str]
_GLOSSARY_CACHE: tuple[str, int, dict[str, str]] | None = None


def api_key_signature(provider: TranslationProvider | str, api_key: str) -> str:
    """Return a short hash identifying a verified (provider, api_key) pair without storing secrets."""
    p = TranslationProvider(provider).value
    payload = f"{p}|{api_key.strip()}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def get_glossary_path(*, for_write: bool = False) -> Path | None:
    """Locate editable `configs/glossary.json` (supports frozen exe and source tree)."""
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "configs" / "glossary.json")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "configs" / "glossary.json")
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "configs" / "glossary.json",
            Path.cwd() / "configs" / "glossary.json",
        ]
    )
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    if for_write:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent / "configs" / "glossary.json"
        return repo_root / "configs" / "glossary.json"
    return None


def load_glossary(path: Path | None = None) -> dict[str, str]:
    """Load user-editable Chinese -> Vietnamese terminology glossary, cached by mtime."""
    global _GLOSSARY_CACHE
    target = path or get_glossary_path(for_write=False)
    if target is None or not target.exists():
        return {}
    try:
        mtime_ns = target.stat().st_mtime_ns
        key = str(target.resolve())
        if (
            _GLOSSARY_CACHE is not None
            and _GLOSSARY_CACHE[0] == key
            and _GLOSSARY_CACHE[1] == mtime_ns
        ):
            return dict(_GLOSSARY_CACHE[2])
        raw = json.loads(target.read_text(encoding="utf-8"))
        data = (
            {
                str(k).strip(): str(v).strip()
                for k, v in raw.items()
                if str(k).strip() and str(v).strip()
            }
            if isinstance(raw, dict)
            else {}
        )
        _GLOSSARY_CACHE = (key, mtime_ns, data)
        return dict(data)
    except Exception:
        return {}


def save_glossary(glossary: dict[str, str], path: Path | None = None) -> Path:
    """Persist glossary dictionary atomically to `configs/glossary.json` and refresh cache."""
    global _GLOSSARY_CACHE
    target = path or get_glossary_path(for_write=True)
    if target is None:
        target = Path.cwd() / "configs" / "glossary.json"
    cleaned = {
        str(k).strip(): str(v).strip()
        for k, v in glossary.items()
        if str(k).strip() and str(v).strip()
    }
    _atomic_write_text(target, json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n")
    try:
        _GLOSSARY_CACHE = (str(target.resolve()), target.stat().st_mtime_ns, cleaned)
    except Exception:
        _GLOSSARY_CACHE = None
    return target


def _extract_error_message(raw_body: str) -> str:
    if not raw_body:
        return ""
    try:
        data = json.loads(raw_body)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str) and err:
                return err
            if data.get("message"):
                return str(data["message"])
    except Exception:
        pass
    return raw_body.strip()[:240]


def _classify_http_error(code: int, message: str) -> ApiErrorKind:
    low = message.lower()
    if code == 401:
        return ApiErrorKind.UNAUTHORIZED
    if code == 403:
        return ApiErrorKind.FORBIDDEN
    if code == 404:
        return ApiErrorKind.MODEL_NOT_FOUND
    if code == 402 or "insufficient" in low or "quota" in low or "balance" in low or "credit" in low:
        return ApiErrorKind.QUOTA_EXHAUSTED
    if code == 429:
        return ApiErrorKind.RATE_LIMITED
    return ApiErrorKind.HTTP_ERROR


class _ApiCallError(Exception):
    def __init__(self, kind: ApiErrorKind, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.kind in {
            ApiErrorKind.RATE_LIMITED,
            ApiErrorKind.TIMEOUT,
            ApiErrorKind.HTTP_ERROR,
        } and (self.status_code is None or self.status_code >= 500 or self.status_code == 429)


def _request_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    *,
    method: str = "POST",
    timeout_sec: float,
) -> dict[str, Any]:
    body = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec, context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw_err = ""
        try:
            raw_err = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        msg = _extract_error_message(raw_err) or str(exc.reason or f"HTTP {exc.code}")
        kind = _classify_http_error(exc.code, msg)
        raise _ApiCallError(kind, f"HTTP {exc.code}: {msg}", status_code=exc.code) from exc
    except TimeoutError as exc:
        raise _ApiCallError(ApiErrorKind.TIMEOUT, f"Request timed out: {exc}") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise _ApiCallError(ApiErrorKind.TIMEOUT, f"Request timed out: {exc.reason}") from exc
        raise _ApiCallError(
            ApiErrorKind.OFFLINE_NETWORK,
            f"Network unreachable: {exc.reason}",
        ) from exc
    except json.JSONDecodeError as exc:
        raise _ApiCallError(ApiErrorKind.PARSE_ERROR, f"Invalid JSON from API: {exc}") from exc


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout_sec: float,
) -> dict[str, Any]:
    return _request_json(url, headers, payload, method="POST", timeout_sec=timeout_sec)


def _call_provider_chat(
    provider: TranslationProvider,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int = 2048,
    timeout_sec: float = 45.0,
) -> str:
    spec = PROVIDER_SPECS[provider]
    key = api_key.strip()
    if not key:
        raise _ApiCallError(ApiErrorKind.EMPTY_KEY, "API key is empty.")
    chosen_model = model.strip() or spec.default_model

    if spec.wire_format == "gemini":
        encoded_model = urllib.parse.quote(chosen_model, safe="-._")
        url = spec.endpoint_url.format(model=encoded_model)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        data = _post_json(url, headers, payload, timeout_sec=timeout_sec)
        try:
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            return "".join(str(p.get("text", "")) for p in parts).strip()
        except (IndexError, KeyError, TypeError) as exc:
            raise _ApiCallError(
                ApiErrorKind.PARSE_ERROR, f"Unexpected Gemini response shape: {data}"
            ) from exc

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {key}",
    }
    if provider == TranslationProvider.OPENROUTER:
        headers["X-Title"] = "Hardsub Extractor"

    payload = {
        "model": chosen_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    if "reasoner" not in chosen_model.lower():
        payload["response_format"] = {"type": "json_object"}

    try:
        data = _post_json(spec.endpoint_url, headers, payload, timeout_sec=timeout_sec)
    except _ApiCallError as exc:
        # Some OpenRouter/third-party models reject `response_format=json_object`; retry once without it.
        if exc.status_code == 400 and "response_format" in payload:
            payload.pop("response_format", None)
            data = _post_json(spec.endpoint_url, headers, payload, timeout_sec=timeout_sec)
        else:
            raise

    try:
        choices = data.get("choices") or []
        content = choices[0]["message"]["content"]
        return str(content).strip()
    except (IndexError, KeyError, TypeError) as exc:
        raise _ApiCallError(
            ApiErrorKind.PARSE_ERROR, f"Unexpected API response shape: {data}"
        ) from exc


_OPENAI_NON_CHAT_HINTS = (
    "whisper",
    "tts",
    "dall-e",
    "embedding",
    "moderation",
    "realtime",
    "audio",
    "transcribe",
    "sora",
    "image",
    "instruct",
    "babbage",
    "davinci",
)
_OPENAI_CHAT_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")


def sort_models_with_recommended(
    provider: TranslationProvider,
    models: list[str],
) -> list[str]:
    """Place recommended models that exist in `models` first, followed by sorted remaining models."""
    seen: set[str] = set()
    unique: list[str] = []
    for m in models:
        clean = str(m).strip()
        if clean and clean not in seen:
            seen.add(clean)
            unique.append(clean)

    rec_order = PROVIDER_SPECS[provider].preset_models
    recommended = [m for m in rec_order if m in seen]
    rec_set = set(recommended)
    others = sorted((m for m in unique if m not in rec_set), key=str.lower)
    return recommended + others


def fetch_available_models(
    provider: TranslationProvider,
    api_key: str,
    *,
    timeout_sec: float = 12.0,
) -> list[str]:
    """Fetch live chat/text models permitted by this API key from the provider endpoint."""
    key = api_key.strip()
    if not key:
        raise _ApiCallError(ApiErrorKind.EMPTY_KEY, "API key is empty.")

    if provider == TranslationProvider.GEMINI:
        url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200"
        data = _request_json(
            url,
            {"x-goog-api-key": key},
            method="GET",
            timeout_sec=timeout_sec,
        )
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            raise _ApiCallError(
                ApiErrorKind.PARSE_ERROR, "Gemini models response is missing 'models' list."
            )
        found: list[str] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            methods = entry.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(entry.get("name") or "").strip()
            if name.startswith("models/"):
                name = name[len("models/") :]
            if name and "embedding" not in name.lower():
                found.append(name)
        if not found:
            raise _ApiCallError(
                ApiErrorKind.MODEL_NOT_FOUND,
                "API key is valid, but no generateContent models were returned.",
            )
        return sort_models_with_recommended(provider, found)

    headers = {"Authorization": f"Bearer {key}"}
    if provider == TranslationProvider.OPENAI:
        data = _request_json(
            "https://api.openai.com/v1/models",
            headers,
            method="GET",
            timeout_sec=timeout_sec,
        )
        raw_models = data.get("data")
        if not isinstance(raw_models, list):
            raise _ApiCallError(
                ApiErrorKind.PARSE_ERROR, "OpenAI models response is missing 'data' list."
            )
        found = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            mid = str(entry.get("id") or "").strip()
            low = mid.lower()
            if not mid:
                continue
            if not low.startswith(_OPENAI_CHAT_PREFIXES):
                continue
            if any(h in low for h in _OPENAI_NON_CHAT_HINTS):
                continue
            found.append(mid)
        if not found:
            raise _ApiCallError(
                ApiErrorKind.MODEL_NOT_FOUND,
                "API key is valid, but no chat models were returned for this account.",
            )
        return sort_models_with_recommended(provider, found)

    if provider == TranslationProvider.DEEPSEEK:
        data = _request_json(
            "https://api.deepseek.com/models",
            headers,
            method="GET",
            timeout_sec=timeout_sec,
        )
        raw_models = data.get("data")
        if not isinstance(raw_models, list):
            raise _ApiCallError(
                ApiErrorKind.PARSE_ERROR, "DeepSeek models response is missing 'data' list."
            )
        found = [
            str(entry.get("id") or "").strip()
            for entry in raw_models
            if isinstance(entry, dict) and str(entry.get("id") or "").strip()
        ]
        if not found:
            raise _ApiCallError(
                ApiErrorKind.MODEL_NOT_FOUND, "DeepSeek returned an empty model list."
            )
        return sort_models_with_recommended(provider, found)

    # OpenRouter: `/models` can be public even for bad keys, so verify key first via `/auth/key`.
    or_headers = {**headers, "X-Title": "Hardsub Extractor"}
    _request_json(
        "https://openrouter.ai/api/v1/auth/key",
        or_headers,
        method="GET",
        timeout_sec=timeout_sec,
    )
    data = _request_json(
        "https://openrouter.ai/api/v1/models",
        or_headers,
        method="GET",
        timeout_sec=timeout_sec,
    )
    raw_models = data.get("data")
    if not isinstance(raw_models, list):
        raise _ApiCallError(
            ApiErrorKind.PARSE_ERROR, "OpenRouter models response is missing 'data' list."
        )
    found = []
    for entry in raw_models:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("id") or "").strip()
        if not mid:
            continue
        arch = entry.get("architecture")
        if isinstance(arch, dict):
            out_mods = arch.get("output_modalities")
            if isinstance(out_mods, list) and out_mods and "text" not in out_mods:
                continue
        found.append(mid)
    if not found:
        raise _ApiCallError(
            ApiErrorKind.MODEL_NOT_FOUND, "OpenRouter returned an empty model list."
        )
    return sort_models_with_recommended(provider, found)


def verify_api_key(
    provider: TranslationProvider | str,
    api_key: str,
    model: str | None = None,
    *,
    timeout_sec: float = 12.0,
) -> ApiVerificationResult:
    """Verify API key live and fetch the sorted list of models permitted for that key."""
    prov = TranslationProvider(provider)
    spec = PROVIDER_SPECS[prov]
    preferred_model = (model or "").strip()
    if not api_key.strip():
        return ApiVerificationResult(
            ok=False,
            provider=prov,
            model="",
            latency_ms=0,
            status_code=None,
            error_kind=ApiErrorKind.EMPTY_KEY,
            detail="Please enter an API key before verifying.",
            available_models=[],
        )

    t0 = time.perf_counter()
    try:
        models = fetch_available_models(prov, api_key, timeout_sec=timeout_sec)
        latency = int(round((time.perf_counter() - t0) * 1000.0))
        chosen_model = (
            preferred_model
            if preferred_model in models
            else (spec.default_model if spec.default_model in models else models[0])
        )
        return ApiVerificationResult(
            ok=True,
            provider=prov,
            model=chosen_model,
            latency_ms=latency,
            status_code=200,
            error_kind=ApiErrorKind.OK,
            detail=f"Verified {spec.display_name} in {latency} ms · {len(models)} models available.",
            available_models=models,
        )
    except _ApiCallError as exc:
        latency = int(round((time.perf_counter() - t0) * 1000.0))
        return ApiVerificationResult(
            ok=False,
            provider=prov,
            model="",
            latency_ms=latency,
            status_code=exc.status_code,
            error_kind=exc.kind,
            detail=str(exc),
            available_models=[],
        )


def _filter_glossary_for_batch(
    glossary: dict[str, str],
    texts: list[str],
) -> dict[str, str]:
    if not glossary:
        return {}
    corpus = "\n".join(texts)
    return {k: v for k, v in glossary.items() if k and v and k in corpus}


def _strip_json_fences(raw: str) -> str:
    txt = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    if txt.startswith("{") and txt.endswith("}"):
        return txt
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        return txt[start : end + 1]
    return txt


def _parse_translation_response(raw: str, target_ids: set[int]) -> dict[int, str]:
    cleaned = _strip_json_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise _ApiCallError(ApiErrorKind.PARSE_ERROR, f"Invalid JSON output: {exc}") from exc

    rows = data.get("translations") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise _ApiCallError(ApiErrorKind.PARSE_ERROR, "Missing 'translations' list in response.")

    out: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            item_id = int(row["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if item_id not in target_ids:
            continue
        vi = str(row.get("vi") or "").strip()
        if vi:
            out[item_id] = vi
    return out


def _translate_id_group(
    segments: list[SubtitleSegment],
    batch_pos_indices: list[int],
    config: TranslationConfig,
    glossary: dict[str, str],
    *,
    stop_event: threading.Event | None = None,
) -> dict[int, str]:
    """Translate a list of segment positions with surrounding context, retrying/splitting missing IDs."""
    if not batch_pos_indices:
        return {}
    if stop_event is not None and stop_event.is_set():
        return {}

    first_pos = min(batch_pos_indices)
    last_pos = max(batch_pos_indices)
    prev_start = max(0, first_pos - max(0, config.context_prev))
    next_end = min(len(segments), last_pos + 1 + max(0, config.context_next))

    target_set = set(batch_pos_indices)
    context_before = [
        {"id": p, "zh": segments[p].text.strip(), "vi": segments[p].translated_text.strip()}
        for p in range(prev_start, first_pos)
        if p not in target_set and segments[p].text.strip()
    ]
    context_after = [
        {"id": p, "zh": segments[p].text.strip()}
        for p in range(last_pos + 1, next_end)
        if p not in target_set and segments[p].text.strip()
    ]

    remaining = list(batch_pos_indices)
    collected: dict[int, str] = {}

    for attempt in range(max(0, config.max_retries) + 1):
        if not remaining or (stop_event is not None and stop_event.is_set()):
            break

        targets_payload = [{"id": p, "zh": segments[p].text.strip()} for p in remaining]
        batch_texts = [t["zh"] for t in targets_payload] + [c["zh"] for c in context_before] + [
            c["zh"] for c in context_after
        ]
        matched_glossary = _filter_glossary_for_batch(glossary, batch_texts)

        system_lines = [
            "You are a skilled Vietnamese subtitle translator for Chinese animation/donghua and short videos.",
            "Translate ONLY items inside 'translate' from Chinese into natural, concise spoken Vietnamese.",
            "Use 'context_before' and 'context_after' solely to maintain pronouns, tone, and split-sentence flow; do NOT include context items in output.",
            "Return strictly valid JSON matching: {\"translations\": [{\"id\": <int>, \"vi\": \"...\"}]}.",
            "Preserve exact 'id' integers 1-to-1 and keep each cue short enough for subtitles.",
        ]
        if matched_glossary:
            system_lines.append(
                "Mandatory Vietnamese glossary terms (apply consistently whenever the Chinese term appears): "
                + json.dumps(matched_glossary, ensure_ascii=False)
            )
        user_payload = {
            "context_before": context_before,
            "translate": targets_payload,
            "context_after": context_after,
        }

        try:
            raw = _call_provider_chat(
                config.provider,
                config.model,
                config.api_key,
                "\n".join(system_lines),
                json.dumps(user_payload, ensure_ascii=False),
                max_tokens=max(512, len(remaining) * 96),
                timeout_sec=config.timeout_sec,
            )
            parsed = _parse_translation_response(raw, set(remaining))
            collected.update(parsed)
            remaining = [p for p in remaining if p not in collected]
            if not remaining:
                break
        except _ApiCallError as exc:
            if not exc.retryable and exc.kind != ApiErrorKind.PARSE_ERROR:
                raise
            if attempt >= config.max_retries:
                if len(remaining) == 1:
                    break
            else:
                delay = 1.5 * (2**attempt)
                if stop_event is not None and stop_event.wait(delay):
                    break
                if stop_event is None:
                    time.sleep(delay)

    # Split remaining multi-item batch into halves so isolated tough lines never drop neighbors.
    if remaining and len(remaining) > 1 and not (stop_event is not None and stop_event.is_set()):
        mid = len(remaining) // 2
        collected.update(
            _translate_id_group(
                segments, remaining[:mid], config, glossary, stop_event=stop_event
            )
        )
        collected.update(
            _translate_id_group(
                segments, remaining[mid:], config, glossary, stop_event=stop_event
            )
        )

    return collected


def translate_segments(
    segments: list[SubtitleSegment],
    config: TranslationConfig,
    *,
    target_indices: list[int] | None = None,
    glossary: dict[str, str] | None = None,
    untranslated_only: bool = False,
    progress_cb: Callable[[TranslationProgress], None] | None = None,
    stop_event: threading.Event | None = None,
) -> TranslationSummary:
    """Translate specified segments into Vietnamese in context-aware batches."""
    if target_indices is None:
        indices = [i for i, seg in enumerate(segments) if seg.text.strip()]
    else:
        indices = [
            i for i in target_indices if 0 <= i < len(segments) and segments[i].text.strip()
        ]
    if untranslated_only:
        indices = [i for i in indices if not segments[i].translated_text.strip()]

    total = len(indices)
    if total == 0:
        return TranslationSummary(translated_count=0, total_targeted=0)

    active_glossary = load_glossary() if glossary is None else glossary
    bsize = max(1, int(config.batch_size))
    batches = [indices[i : i + bsize] for i in range(0, total, bsize)]
    total_batches = len(batches)

    done = 0
    translated_count = 0
    failed_indices: list[int] = []
    aborted_reason = ""

    for b_idx, batch in enumerate(batches, start=1):
        if stop_event is not None and stop_event.is_set():
            aborted_reason = "Cancelled"
            break
        try:
            mapping = _translate_id_group(
                segments,
                batch,
                config,
                active_glossary,
                stop_event=stop_event,
            )
        except _ApiCallError as exc:
            aborted_reason = str(exc)
            failed_indices.extend(batch)
            break

        for pos in batch:
            vi = mapping.get(pos, "").strip()
            if vi:
                segments[pos].translated_text = vi
                translated_count += 1
            else:
                failed_indices.append(pos)
            done += 1

        if progress_cb is not None:
            progress_cb(
                TranslationProgress(
                    done=done,
                    total=total,
                    batch_idx=b_idx,
                    total_batches=total_batches,
                    failed_indices=list(failed_indices),
                    message=f"Batch {b_idx}/{total_batches} · {done}/{total}",
                )
            )

    return TranslationSummary(
        translated_count=translated_count,
        total_targeted=total,
        failed_indices=failed_indices,
        aborted_reason=aborted_reason,
    )


def translate_single_segment(
    segments: list[SubtitleSegment],
    target_idx: int,
    config: TranslationConfig,
    *,
    glossary: dict[str, str] | None = None,
) -> str:
    """Re-translate a single segment using its neighbors for context."""
    if not (0 <= target_idx < len(segments)) or not segments[target_idx].text.strip():
        return ""
    active_glossary = load_glossary() if glossary is None else glossary
    mapping = _translate_id_group(
        segments,
        [target_idx],
        config,
        active_glossary,
        stop_event=None,
    )
    vi = mapping.get(target_idx, "").strip()
    if vi:
        segments[target_idx].translated_text = vi
    return vi
