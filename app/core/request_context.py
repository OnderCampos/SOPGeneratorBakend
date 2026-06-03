from __future__ import annotations

from contextvars import Token, ContextVar
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RequestContext:
    email: str = ""
    user_id: str = ""


_request_context: ContextVar[RequestContext] = ContextVar(
    "request_context",
    default=RequestContext(),
)


def set_request_context(*, email: str = "", user_id: str = "") -> Token[RequestContext]:
    return _request_context.set(
        RequestContext(
            email=email.strip(),
            user_id=user_id.strip(),
        )
    )


def reset_request_context(token: Token[RequestContext]) -> None:
    _request_context.reset(token)


def get_request_context() -> RequestContext:
    return _request_context.get()
