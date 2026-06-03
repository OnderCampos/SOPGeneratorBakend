import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes.sop import router as sop_router
from app.core.config import get_settings
from app.core.request_context import reset_request_context, set_request_context
from app.services.token_usage import TokenUsage

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SOP Generator Standalone API",
        version="1.0.8",
        description="Standalone FastAPI service that generates SAP operational SOP documents from files or descriptions.",
    )

    if settings.cors_allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allowed_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "Content-Disposition",
                *TokenUsage().to_headers().keys(),
            ],
        )

    @app.middleware("http")
    async def attach_token_usage_headers(request: Request, call_next):
        request.state.token_usage = TokenUsage()
        context_token = set_request_context(
            email=_first_present_header(request, "x-user-email", "x-email", "email"),
            user_id=_first_present_header(request, "x-user-id", "x-userid"),
        )
        try:
            response = await call_next(request)
        finally:
            reset_request_context(context_token)
        for name, value in request.state.token_usage.to_headers().items():
            response.headers[name] = value
        return response

    app.include_router(sop_router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled application error on %s", request.url.path, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    return app


def _first_present_header(request: Request, *names: str) -> str:
    for name in names:
        value = request.headers.get(name)
        if value:
            return value
    return ""


app = create_app()
