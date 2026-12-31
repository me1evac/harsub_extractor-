"""Tests for AI translation client, API verification, glossary, and ID-alignment retries."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

from hardsub_extractor.models import ApiErrorKind, ReviewStatus, SubtitleSegment, TranslationProvider
from hardsub_extractor.translator import (
    PROVIDER_SPECS,
    TranslationConfig,
    load_glossary,
    save_glossary,
    translate_segments,
    translate_single_segment,
    verify_api_key,
)


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self._raw = json.dumps(body, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_only_cloud_ai_providers_registered() -> None:
    assert set(PROVIDER_SPECS.keys()) == {
        TranslationProvider.GEMINI,
        TranslationProvider.OPENAI,
        TranslationProvider.DEEPSEEK,
        TranslationProvider.OPENROUTER,
    }


def test_verify_api_key_fetches_sorts_and_reports_errors(monkeypatch) -> None:
    # Empty key fails immediately without network I/O
    empty = verify_api_key(TranslationProvider.GEMINI, "   ")
    assert not empty.ok
    assert empty.error_kind == ApiErrorKind.EMPTY_KEY
    assert empty.available_models == []

    # Gemini live GET /models filters generateContent, puts recommended first, sorts rest.
    def _gemini_models_ok(req, timeout=None, context=None):
        assert req.get_method() == "GET"
        assert req.get_header("X-goog-api-key") == "valid-key"
        return _FakeResponse(
            {
                "models": [
                    {
                        "name": "models/gemini-1.5-pro",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/text-embedding-004",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                    {
                        "name": "models/gemini-2.5-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-2.0-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _gemini_models_ok)
    res_ok = verify_api_key(TranslationProvider.GEMINI, "valid-key")
    assert res_ok.ok
    assert res_ok.error_kind == ApiErrorKind.OK
    assert res_ok.model == "gemini-2.5-flash"
    # Recommended 'gemini-2.5-flash' pinned first; remaining sorted alphabetically.
    assert res_ok.available_models == ["gemini-2.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"]

    # OpenAI filters non-chat models & surfaces empty allowed model list as error (no silent fallback)
    def _openai_no_chat(req, timeout=None, context=None):
        return _FakeResponse({"data": [{"id": "whisper-1"}, {"id": "dall-e-3"}]})

    monkeypatch.setattr(urllib.request, "urlopen", _openai_no_chat)
    res_empty = verify_api_key(TranslationProvider.OPENAI, "valid-but-restricted")
    assert not res_empty.ok
    assert res_empty.error_kind == ApiErrorKind.MODEL_NOT_FOUND

    # OpenRouter checks /auth/key AND /models
    def _openrouter_ok(req, timeout=None, context=None):
        if req.full_url.endswith("/auth/key"):
            return _FakeResponse({"data": {"label": "user-key"}})
        return _FakeResponse(
            {
                "data": [
                    {"id": "anthropic/claude-3.5-sonnet", "architecture": {"output_modalities": ["text"]}},
                    {"id": "stabilityai/sdxl", "architecture": {"output_modalities": ["image"]}},
                    {"id": "google/gemini-2.5-flash", "architecture": {"output_modalities": ["text"]}},
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", _openrouter_ok)
    res_or = verify_api_key(TranslationProvider.OPENROUTER, "or-key")
    assert res_or.ok
    assert res_or.available_models == ["google/gemini-2.5-flash", "anthropic/claude-3.5-sonnet"]

    # HTTP 401 Unauthorized (OpenAI)
    def _http_401(req, timeout=None, context=None):
        raise urllib.error.HTTPError(
            req.full_url,
            401,
            "Unauthorized",
            None,
            io.BytesIO(b'{"error": {"message": "Incorrect API key"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _http_401)
    res_401 = verify_api_key(TranslationProvider.OPENAI, "bad-key")
    assert not res_401.ok
    assert res_401.error_kind == ApiErrorKind.UNAUTHORIZED
    assert "Incorrect API key" in res_401.detail

    # Network offline URLError
    def _offline(req, timeout=None, context=None):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(urllib.request, "urlopen", _offline)
    res_net = verify_api_key(TranslationProvider.DEEPSEEK, "some-key")
    assert not res_net.ok
    assert res_net.error_kind == ApiErrorKind.OFFLINE_NETWORK


def test_glossary_roundtrip_and_batch_context_id_retry(monkeypatch, tmp_path) -> None:
    gpath = tmp_path / "glossary.json"
    save_glossary({"不灭魔躯": "Bất Diệt Ma Khu", "大师兄": "Đại sư huynh"}, path=gpath)
    loaded = load_glossary(path=gpath)
    assert loaded == {"不灭魔躯": "Bất Diệt Ma Khu", "大师兄": "Đại sư huynh"}

    segs = [
        SubtitleSegment(1, 0, 1000, "什么？", 0.95, ReviewStatus.APPROVED),
        SubtitleSegment(2, 1000, 2000, "不灭魔躯！", 0.95, ReviewStatus.APPROVED),
        SubtitleSegment(3, 2000, 3000, "走吧", 0.95, ReviewStatus.APPROVED),
    ]

    calls: list[dict] = []

    def _mock_openrouter(req, timeout=None, context=None):
        body = json.loads(req.data.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        usr_msg = json.loads(body["messages"][1]["content"])
        calls.append({"sys": sys_msg, "user": usr_msg})
        # First call intentionally omits id=2 so retry logic must recover id=2 alone.
        if len(calls) == 1:
            resp_obj = {
                "translations": [
                    {"id": 0, "vi": "Cái gì?"},
                    {"id": 2, "vi": "Đi thôi"},
                ]
            }
        else:
            resp_obj = {"translations": [{"id": 1, "vi": "Bất Diệt Ma Khu!"}]}
        return _FakeResponse({"choices": [{"message": {"content": json.dumps(resp_obj)}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _mock_openrouter)
    cfg = TranslationConfig(
        provider=TranslationProvider.OPENROUTER,
        model="google/gemini-2.5-flash",
        api_key="or-key",
        batch_size=20,
        max_retries=2,
    )
    summary = translate_segments(segs, cfg, glossary=loaded)
    assert summary.translated_count == 3
    assert summary.failed_indices == []
    assert segs[0].translated_text == "Cái gì?"
    assert segs[1].translated_text == "Bất Diệt Ma Khu!"
    assert segs[2].translated_text == "Đi thôi"
    assert "Bất Diệt Ma Khu" in calls[0]["sys"]
    assert "Đại sư huynh" not in calls[0]["sys"]  # Filtered to terms present in batch

    # Single-line retranslate
    def _mock_single(req, timeout=None, context=None):
        resp_obj = {"translations": [{"id": 0, "vi": "Chuyện gì vậy?"}]}
        return _FakeResponse({"choices": [{"message": {"content": json.dumps(resp_obj)}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _mock_single)
    vi = translate_single_segment(segs, 0, cfg, glossary=loaded)
    assert vi == "Chuyện gì vậy?"
    assert segs[0].translated_text == "Chuyện gì vậy?"
