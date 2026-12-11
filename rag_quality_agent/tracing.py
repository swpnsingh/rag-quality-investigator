"""One trace per research query, sent to Langfuse or persisted locally."""

from __future__ import annotations

import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<!\w)\+?(?:\d[\s().-]*){9,}\d(?!\w)")
_SECRET = re.compile(r"\b(?:sk-[A-Z0-9_-]{12,}|Bearer\s+\S+)\b", re.IGNORECASE)
_SENSITIVE_KEYS = {"api_key", "authorization", "password", "secret", "secret_key", "access_token"}


def _redact_phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[REDACTED]" if 10 <= len(digits) <= 15 else match.group()


def sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if str(key).lower() in _SENSITIVE_KEYS else sanitize(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize(item) for item in value)
    if isinstance(value, str):
        value = _EMAIL.sub("[REDACTED]", value)
        value = _PHONE.sub(_redact_phone, value)
        return _SECRET.sub("[REDACTED]", value)
    return value


@dataclass
class Span:
    id: str
    parent_id: str | None
    name: str
    kind: str
    start_ms: float
    duration_ms: float = 0.0
    status: str = "ok"
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)


class LocalTracer:
    backend = "local"

    def __init__(self) -> None:
        self.trace_id = uuid.uuid4().hex
        self.spans: list[Span] = []
        self._active: list[Span] = []
        self._start = time.perf_counter()

    @contextmanager
    def observe(self, name: str, kind: str = "span", **inputs: Any) -> Iterator[dict[str, Any]]:
        span = Span(
            id=uuid.uuid4().hex[:16],
            parent_id=self._active[-1].id if self._active else None,
            name=name,
            kind=kind,
            start_ms=round((time.perf_counter() - self._start) * 1000, 3),
            input=inputs,
        )
        self.spans.append(span)
        self._active.append(span)
        started = time.perf_counter()
        try:
            yield span.output
        except Exception as error:
            span.status = "error"
            span.output["error_type"] = type(error).__name__
            raise
        finally:
            span.duration_ms = round((time.perf_counter() - started) * 1000, 3)
            self._active.pop()

    def flush(self) -> None:
        return None

    def trace_url(self) -> str | None:
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "backend": self.backend,
            "spans": [asdict(span) for span in self.spans],
        }


class LangfuseTracer:
    backend = "langfuse"

    def __init__(self) -> None:
        from langfuse import get_client

        self.client = get_client()
        self.trace_id: str | None = None
        self._local = LocalTracer()
        self.spans = self._local.spans

    @contextmanager
    def observe(self, name: str, kind: str = "span", **inputs: Any) -> Iterator[dict[str, Any]]:
        as_type = {"agent": "agent", "generation": "generation", "retriever": "retriever"}.get(kind, "span")
        with self.client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=sanitize(inputs),
        ) as observation:
            if self.trace_id is None:
                self.trace_id = self.client.get_current_trace_id()
            with self._local.observe(name, kind, **inputs) as fields:
                try:
                    yield fields
                except Exception as error:
                    observation.update(
                        level="ERROR",
                        status_message=sanitize(f"{type(error).__name__}: {error}"),
                    )
                    raise
                finally:
                    extra: dict[str, Any] = {}
                    if kind == "generation":
                        usage = {
                            key: fields[source]
                            for key, source in (
                                ("input", "input_tokens"),
                                ("output", "output_tokens"),
                            )
                            if isinstance(fields.get(source), int)
                        }
                        if usage:
                            extra["usage_details"] = usage
                        if fields.get("model"):
                            extra["model"] = fields["model"]
                    if fields.get("error"):
                        observation.update(
                            level="ERROR",
                            status_message=sanitize(fields["error"]),
                        )
                    observation.update(output=sanitize(fields), **extra)

    def flush(self) -> None:
        self.client.flush()

    def trace_url(self) -> str | None:
        return self.client.get_trace_url(trace_id=self.trace_id) if self.trace_id else None

    def to_dict(self) -> dict[str, Any]:
        data = self._local.to_dict()
        data.update(trace_id=self.trace_id, backend=self.backend, url=self.trace_url())
        return data


def langfuse_configured() -> bool:
    has_public = bool(os.getenv("LANGFUSE_PUBLIC_KEY"))
    has_secret = bool(os.getenv("LANGFUSE_SECRET_KEY"))
    if has_public != has_secret:
        raise RuntimeError("Set both Langfuse keys or leave both unset.")
    return has_public and has_secret


def build_tracer(force_local: bool = False) -> LocalTracer | LangfuseTracer:
    return LangfuseTracer() if not force_local and langfuse_configured() else LocalTracer()
