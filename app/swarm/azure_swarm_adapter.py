from __future__ import annotations

import json
import logging
import random
import time
from types import SimpleNamespace
from typing import Any

import openai
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import AzureChatOpenAI

from app.services.llmops_logging import LLMOpsLogger

logger = logging.getLogger(__name__)


class SwarmToolFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class SwarmToolCall:
    def __init__(self, tool_id: str, name: str, arguments: str):
        self.id = tool_id
        self.type = "function"
        self.function = SwarmToolFunction(name=name, arguments=arguments)


class SwarmMessage:
    def __init__(
        self,
        content: str,
        tool_calls: list[SwarmToolCall] | None = None,
        usage_metadata: dict[str, Any] | None = None,
        response_metadata: dict[str, Any] | None = None,
    ):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls
        self.sender: str | None = None
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata

    def model_dump_json(self) -> str:
        payload: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    },
                }
                for tool_call in (self.tool_calls or [])
            ]
            or None,
        }
        if self.sender:
            payload["sender"] = self.sender
        if self.usage_metadata:
            payload["usage_metadata"] = self.usage_metadata
        if self.response_metadata:
            payload["response_metadata"] = self.response_metadata
        return json.dumps(payload)


class AzureSwarmClient:
    def __init__(
        self,
        chat_model: AzureChatOpenAI,
        llmops_logger: LLMOpsLogger | None = None,
    ):
        self.chat = SimpleNamespace(
            completions=_AzureSwarmCompletions(chat_model, llmops_logger)
        )


class _AzureSwarmCompletions:
    def __init__(
        self,
        chat_model: AzureChatOpenAI,
        llmops_logger: LLMOpsLogger | None = None,
    ):
        self.chat_model = chat_model
        self.llmops_logger = llmops_logger

    def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        stream: bool = False,
        parallel_tool_calls: bool = True,
    ) -> Any:
        if stream:
            raise NotImplementedError("Streaming is not implemented for AzureChatOpenAI.")

        started_at = time.perf_counter()
        runnable = self.chat_model
        if tools:
            bind_kwargs: dict[str, Any] = {"parallel_tool_calls": parallel_tool_calls}
            if tool_choice:
                bind_kwargs["tool_choice"] = tool_choice
            runnable = self.chat_model.bind_tools(tools, **bind_kwargs)

        langchain_messages = self._to_langchain_messages(messages)
        
        max_retries = 7
        initial_backoff = 3.0
        backoff_factor = 2.0
        max_backoff = 45.0

        for attempt in range(max_retries + 1):
            try:
                response = runnable.invoke(langchain_messages)
                break
            except (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
            ) as exc:
                if attempt == max_retries:
                    self._log_failure(
                        model=model,
                        messages=messages,
                        error=exc,
                        latency_ms=self._elapsed_ms(started_at),
                    )
                    raise
                
                sleep_time = min(initial_backoff * (backoff_factor ** attempt), max_backoff)
                sleep_time = sleep_time * random.uniform(0.5, 1.5)
                
                logger.warning(
                    "Azure OpenAI request failed with transient error: %s. "
                    "Attempt %d/%d. Retrying in %.2f seconds...",
                    exc,
                    attempt + 1,
                    max_retries + 1,
                    sleep_time,
                )
                time.sleep(sleep_time)
            except Exception as exc:
                self._log_failure(
                    model=model,
                    messages=messages,
                    error=exc,
                    latency_ms=self._elapsed_ms(started_at),
                )
                raise

        swarm_message = self._to_swarm_message(response)
        self._log_completion(
            model=model,
            messages=messages,
            swarm_message=swarm_message,
            latency_ms=self._elapsed_ms(started_at),
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=swarm_message)])

    def _elapsed_ms(self, started_at: float) -> int:
        return int((time.perf_counter() - started_at) * 1000)

    def _log_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        swarm_message: SwarmMessage,
        latency_ms: int,
    ) -> None:
        if not self.llmops_logger:
            return
        self.llmops_logger.log_completion(
            model=model,
            messages=messages,
            response_message=swarm_message,
            latency_ms=latency_ms,
            additional_kwargs={},
        )

    def _log_failure(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        error: Exception,
        latency_ms: int,
    ) -> None:
        if not self.llmops_logger:
            return
        self.llmops_logger.log_failure(
            model=model,
            messages=messages,
            error=error,
            latency_ms=latency_ms,
            additional_kwargs={},
        )

    def _to_langchain_messages(self, messages: list[dict[str, Any]]) -> list[Any]:
        converted: list[Any] = []
        for message in messages:
            role = message["role"]
            content = message.get("content") or ""
            if role == "system":
                converted.append(SystemMessage(content=content))
                continue
            if role == "user":
                converted.append(HumanMessage(content=content))
                continue
            if role == "tool":
                converted.append(
                    ToolMessage(
                        content=content,
                        tool_call_id=message["tool_call_id"],
                        name=message.get("tool_name"),
                    )
                )
                continue
            if role == "assistant":
                tool_calls = []
                for tool_call in message.get("tool_calls") or []:
                    tool_calls.append(
                        {
                            "id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "args": json.loads(tool_call["function"]["arguments"] or "{}"),
                            "type": tool_call.get("type", "tool_call"),
                        }
                    )
                converted.append(AIMessage(content=content, tool_calls=tool_calls))
                continue
            raise ValueError(f"Unsupported message role: {role}")
        return converted

    def _to_swarm_message(self, message: AIMessage) -> SwarmMessage:
        tool_calls: list[SwarmToolCall] = []
        for tool_call in message.tool_calls:
            tool_calls.append(
                SwarmToolCall(
                    tool_id=tool_call["id"],
                    name=tool_call["name"],
                    arguments=json.dumps(tool_call.get("args", {}), ensure_ascii=False),
                )
            )
        return SwarmMessage(
            content=message.content or "",
            tool_calls=tool_calls or None,
            usage_metadata=message.usage_metadata,
            response_metadata=message.response_metadata,
        )
