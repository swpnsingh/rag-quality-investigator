import pytest

from rag_quality_agent.tracing import LocalTracer, build_tracer, sanitize


def test_remote_trace_payload_sanitizer_masks_common_pii_and_credentials():
    payload = {
        "query": "Email a.person@example.org or call +1 (415) 555-0132; key sk-proj-abcdefghijklmnop",
        "secret_key": "do-not-export",
    }

    sanitized = sanitize(payload)

    assert "a.person@example.org" not in str(sanitized)
    assert "415" not in str(sanitized)
    assert "sk-proj-abcdefghijklmnop" not in str(sanitized)
    assert sanitized["secret_key"] == "[REDACTED]"


def test_partial_langfuse_keys_are_reported(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "configured")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Set both Langfuse keys"):
        build_tracer()


def test_forced_local_tracer_ignores_partial_remote_configuration(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "configured")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    assert isinstance(build_tracer(force_local=True), LocalTracer)
