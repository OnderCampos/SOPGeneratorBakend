from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any, Mapping
from urllib import error, request

from app.core.request_context import get_request_context

logger = logging.getLogger(__name__)


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text") or "").strip()
                if text:
                    parts.append(text)
                continue
            rendered = json.dumps(item, ensure_ascii=False).strip()
            if rendered:
                parts.append(rendered)
        return "\n".join(parts).strip()
    return str(content).strip()


def _decode_http_error_body(exc: error.HTTPError) -> str:
    try:
        body = exc.read()
    except Exception:
        return ""
    if not body:
        return ""

    charset = "utf-8"
    headers = getattr(exc, "headers", None)
    if headers and hasattr(headers, "get_content_charset"):
        charset = headers.get_content_charset() or charset

    try:
        return body.decode(charset, errors="replace").strip()
    except Exception:
        return body.decode("utf-8", errors="replace").strip()


def _build_timestamp_object(value: datetime) -> dict[str, int]:
    timestamp = value.astimezone(timezone.utc).timestamp()
    seconds = int(timestamp)
    nanoseconds = value.astimezone(timezone.utc).microsecond * 1000
    return {
        "seconds": seconds,
        "nanoseconds": nanoseconds,
    }


class LLMOpsLogger:
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        default_email: str = "",
    ):
        self.endpoint = (endpoint or "").strip()
        self.api_key = (api_key or "").strip()
        self.default_email = default_email.strip()

    @classmethod
    def from_settings(cls, settings: Any) -> "LLMOpsLogger":
        return cls(
            endpoint=getattr(settings, "logging_endpoint", ""),
            api_key=getattr(settings, "llmops_api_key", ""),
            default_email=getattr(settings, "llmops_email", ""),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint and self.api_key)

    def log_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_message: Any,
        latency_ms: int,
        additional_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            payload = self._build_payload(
                model=model,
                messages=messages,
                response_text=self._serialize_response_message(response_message),
                usage_metadata=response_message.usage_metadata,
                response_metadata=response_message.response_metadata,
                latency_ms=latency_ms,
                status="success",
                additional_kwargs=additional_kwargs,
            )
            self._send_async(payload)
        except Exception as exc:
            logger.warning(
                "LLMOps completion logging skipped: endpoint=%s model=%s error=%s",
                self.endpoint,
                model,
                exc,
                exc_info=True,
            )

    def log_failure(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        error: Exception,
        latency_ms: int,
        additional_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            payload = self._build_payload(
                model=model,
                messages=messages,
                response_text=f"{error.__class__.__name__}: {error}",
                usage_metadata=None,
                response_metadata=None,
                latency_ms=latency_ms,
                status="error",
                additional_kwargs=additional_kwargs,
            )
            self._send_async(payload)
        except Exception as exc:
            logger.warning(
                "LLMOps failure logging skipped: endpoint=%s model=%s error=%s",
                self.endpoint,
                model,
                exc,
                exc_info=True,
            )

    def _build_payload(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        response_text: str,
        usage_metadata: Mapping[str, Any] | None,
        response_metadata: Mapping[str, Any] | None,
        latency_ms: int,
        status: str,
        additional_kwargs: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        prompt_tokens = int((usage_metadata or {}).get("input_tokens") or 0)
        completion_tokens = int((usage_metadata or {}).get("output_tokens") or 0)
        total_tokens = int(
            (usage_metadata or {}).get("total_tokens")
            or (prompt_tokens + completion_tokens)
        )
        request_context = get_request_context()

        created_at = datetime.now(timezone.utc)

        return {
            "model": model,
            "prompt": self._serialize_messages(messages),
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency": int(latency_ms),
            "createdAt": _build_timestamp_object(created_at),
            "userID": request_context.user_id,
            "from_cache": self._extract_from_cache(response_metadata, usage_metadata),
            "status": status,
            "email": request_context.email or self.default_email,
        }

    def _serialize_messages(self, messages: list[dict[str, Any]]) -> str:
        rendered_messages: list[str] = []
        for message in messages:
            role = str(message.get("role") or "unknown").upper()
            parts: list[str] = []

            content = _stringify_content(message.get("content"))
            if content:
                parts.append(content)

            if message.get("tool_calls"):
                parts.append(
                    f"tool_calls={json.dumps(message['tool_calls'], ensure_ascii=False)}"
                )

            if role == "TOOL":
                tool_name = str(message.get("tool_name") or "").strip()
                tool_call_id = str(message.get("tool_call_id") or "").strip()
                metadata: list[str] = []
                if tool_name:
                    metadata.append(f"name={tool_name}")
                if tool_call_id:
                    metadata.append(f"id={tool_call_id}")
                if metadata:
                    parts.append(" ".join(metadata))

            if not parts:
                continue

            rendered_messages.append(f"{role}: " + "\n".join(parts))

        prompt_text = "\n\n".join(rendered_messages)
        return json.dumps(
            ["", [{"type": "text", "text": prompt_text}]],
            ensure_ascii=False,
        )

    def _serialize_response_message(self, message: Any) -> str:
        parts: list[str] = []
        content = _stringify_content(message.content)
        if content:
            parts.append(content)
        if message.tool_calls:
            parts.append(
                json.dumps(
                    [
                        {
                            "id": tool_call.id,
                            "type": tool_call.type,
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                        for tool_call in message.tool_calls
                    ],
                    ensure_ascii=False,
                )
            )
        return "\n\n".join(parts).strip()

    def _extract_from_cache(
        self,
        response_metadata: Mapping[str, Any] | None,
        usage_metadata: Mapping[str, Any] | None,
    ) -> bool:
        for container in (response_metadata, usage_metadata):
            if not container:
                continue
            for key in ("from_cache", "cache_hit", "cached"):
                value = container.get(key)
                if value is not None:
                    return bool(value)
        return False

    def _send_async(self, payload: dict[str, Any]) -> None:
        try:
            thread = threading.Thread(
                target=self._post_payload,
                args=(payload,),
                name="llmops-log",
                daemon=True,
            )
            thread.start()
        except Exception as exc:
            logger.warning(
                "LLMOps logging dispatch failed: endpoint=%s error=%s",
                self.endpoint,
                exc,
                exc_info=True,
            )

    def _post_payload(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = request.Request(
            self.endpoint,
            data=body,
            headers={
                "API-Key": self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=10) as response:
                response.read()
        except error.HTTPError as exc:
            response_body = _decode_http_error_body(exc) or "<empty>"
            logger.warning(
                "LLMOps logging request failed: endpoint=%s status=%s reason=%s body=%s",
                self.endpoint,
                exc.code,
                exc.reason,
                response_body,
                exc_info=False,
            )
        except Exception as exc:
            logger.warning(
                "LLMOps logging request failed: endpoint=%s error=%s",
                self.endpoint,
                exc,
                exc_info=False,
            )
