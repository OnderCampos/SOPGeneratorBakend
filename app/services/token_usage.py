from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from app.schemas.sop import TokenUsagePayload


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0

    def add_usage_metadata(self, usage_metadata: Mapping[str, Any] | None) -> None:
        if not usage_metadata:
            return

        input_tokens = int(usage_metadata.get("input_tokens") or 0)
        output_tokens = int(usage_metadata.get("output_tokens") or 0)
        total_tokens = int(
            usage_metadata.get("total_tokens") or (input_tokens + output_tokens)
        )

        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_tokens += total_tokens
        self.call_count += 1

    def merge(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            call_count=self.call_count + other.call_count,
        )

    def to_headers(self) -> dict[str, str]:
        return {
            "X-AI-Input-Tokens": str(self.input_tokens),
            "X-AI-Output-Tokens": str(self.output_tokens),
            "X-AI-Total-Tokens": str(self.total_tokens),
            "X-AI-Call-Count": str(self.call_count),
        }

    def to_payload(self) -> TokenUsagePayload:
        return TokenUsagePayload(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            call_count=self.call_count,
        )


def collect_token_usage_from_swarm_messages(
    messages: Iterable[Mapping[str, Any]],
) -> TokenUsage:
    usage = TokenUsage()
    for message in messages:
        if message.get("role") != "assistant":
            continue
        usage.add_usage_metadata(message.get("usage_metadata"))
    return usage
