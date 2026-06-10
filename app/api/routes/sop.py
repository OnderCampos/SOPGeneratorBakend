from __future__ import annotations

import asyncio
import base64
import logging
import unicodedata
import uuid
from typing import Any, Awaitable, Literal, TypeVar

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.schemas.sop import (
    AnalyzeSopResponse,
    GeneratedDocumentResponse,
    InputImage,
    ParsedInput,
    SopAnalysis,
    ParseSopResponse,
    AnalyzeChunkRequest,
    AnalyzeChunkResponse,
    ConsolidateRequest,
    ConsolidateResponse,
    TaskSubmissionResponse,
    TaskStatusResponse,
    TextChunk,
    ChunkAnalysis,
    FactLedger,
)
from app.services.chunker import Chunker
from app.services.docx_builder import DocumentBuildError, DocxBuilder
from app.services.document_parser import DocumentParser
from app.services.token_usage import TokenUsage
from app.swarm.sop_flow import SopGenerationError, SopSwarmOrchestrator

router = APIRouter(prefix="/api/v1/sops", tags=["sops"])
logger = logging.getLogger(__name__)
T = TypeVar("T")

consolidation_tasks: dict[str, dict[str, Any]] = {}


@router.post("/parse", response_model=ParseSopResponse)
async def parse_sop(
    file: UploadFile | None = File(default=None),
    description: str | None = Form(default=None),
    is_transcript: bool = Form(default=False),
    settings: Settings = Depends(get_settings),
):
    parser = DocumentParser(settings)
    parsed_input = await parser.parse(file, description, is_transcript=is_transcript)
    chunker = Chunker(
        max_chars=getattr(settings, "analysis_chunk_max_chars", 12000),
        overlap_chars=getattr(settings, "analysis_chunk_overlap_chars", 1200),
    )
    chunks = chunker.chunk_parsed_input(parsed_input)
    return ParseSopResponse(parsed_input=parsed_input, chunks=chunks)


@router.post("/analyze_chunk", response_model=AnalyzeChunkResponse)
async def analyze_chunk_endpoint(
    request: Request,
    payload: AnalyzeChunkRequest,
    settings: Settings = Depends(get_settings),
):
    orchestrator = SopSwarmOrchestrator(settings)
    try:
        analysis, usage = await _await_with_optional_timeout(
            asyncio.to_thread(
                orchestrator.analyze_chunk,
                payload.parsed_input,
                payload.chunk,
                payload.previous_analysis,
            ),
            settings.sop_analysis_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=f"Chunk analysis timed out after {settings.sop_analysis_timeout_seconds} seconds.",
        ) from exc
    except SopGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    request.state.token_usage = usage
    return AnalyzeChunkResponse(analysis=analysis, token_usage=usage.to_payload())


@router.post("/consolidate", response_model=TaskSubmissionResponse)
async def consolidate_endpoint(
    payload: ConsolidateRequest,
    settings: Settings = Depends(get_settings),
):
    task_id = str(uuid.uuid4())
    consolidation_tasks[task_id] = {
        "status": "processing",
        "result": None,
        "detail": None,
    }
    
    asyncio.create_task(_run_consolidation_task(task_id, payload, settings))
    return TaskSubmissionResponse(task_id=task_id, status="processing")


@router.get("/consolidate/{task_id}", response_model=TaskStatusResponse)
async def get_consolidation_status(task_id: str):
    task = consolidation_tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return TaskStatusResponse(
        task_id=task_id,
        status=task["status"],
        result=task["result"],
        detail=task["detail"],
    )


async def _run_consolidation_task(task_id: str, payload: ConsolidateRequest, settings: Settings):
    orchestrator = SopSwarmOrchestrator(settings)
    try:
        # No timeout needed because this runs in the background. Azure Load Balancer doesn't monitor background tasks.
        analysis, ledger, usage = await asyncio.to_thread(
            orchestrator.consolidate_chunk_analyses,
            payload.parsed_input,
            payload.chunks,
            payload.chunk_analyses,
        )
        consolidation_tasks[task_id]["status"] = "completed"
        consolidation_tasks[task_id]["result"] = ConsolidateResponse(
            analysis=analysis,
            ledger=ledger,
            token_usage=usage.to_payload()
        )
    except SopGenerationError as exc:
        consolidation_tasks[task_id]["status"] = "error"
        consolidation_tasks[task_id]["detail"] = str(exc)
    except Exception as exc:
        logger.exception(f"Unexpected error in background consolidation task {task_id}", exc_info=exc)
        consolidation_tasks[task_id]["status"] = "error"
        consolidation_tasks[task_id]["detail"] = "An unexpected error occurred during consolidation."


@router.post("/generate")
async def generate_sop(
    request: Request,
    file: UploadFile | None = File(default=None),
    description: str | None = Form(default=None),
    is_transcript: bool = Form(default=False),
    response_format: Literal["file", "json"] = Query(default="file"),
    settings: Settings = Depends(get_settings),
):
    parser = DocumentParser(settings)
    parsed_input = await parser.parse(file, description, is_transcript=is_transcript)

    analysis, analysis_usage = await _analyze_parsed_input(parsed_input, settings)
    return await _build_document_response(
        request,
        analysis,
        settings,
        parsed_input.images,
        analysis_usage,
        response_format=response_format,
    )


@router.post("/analyze", response_model=AnalyzeSopResponse)
async def analyze_sop(
    request: Request,
    file: UploadFile | None = File(default=None),
    description: str | None = Form(default=None),
    is_transcript: bool = Form(default=False),
    settings: Settings = Depends(get_settings),
):
    parser = DocumentParser(settings)
    parsed_input = await parser.parse(file, description, is_transcript=is_transcript)
    analysis, usage = await _analyze_parsed_input(parsed_input, settings)
    request.state.token_usage = usage
    return AnalyzeSopResponse(analysis=analysis, token_usage=usage.to_payload())


@router.post("/document")
async def generate_sop_document(
    request: Request,
    analysis: SopAnalysis,
    response_format: Literal["file", "json"] = Query(default="file"),
    settings: Settings = Depends(get_settings),
):
    return await _build_document_response(
        request,
        analysis,
        settings,
        [],
        response_format=response_format,
    )


async def _analyze_parsed_input(
    parsed_input: ParsedInput,
    settings: Settings,
) -> tuple[SopAnalysis, TokenUsage]:
    orchestrator = SopSwarmOrchestrator(settings)
    try:
        analysis = await _await_with_optional_timeout(
            asyncio.to_thread(orchestrator.analyze, parsed_input),
            settings.sop_analysis_timeout_seconds,
        )
        return analysis, orchestrator.last_token_usage
    except asyncio.TimeoutError as exc:
        logger.warning(
            "SOP analysis timed out after %s seconds",
            settings.sop_analysis_timeout_seconds,
        )
        raise HTTPException(
            status_code=504,
            detail=(
                "The SOP analysis request timed out after "
                f"{settings.sop_analysis_timeout_seconds} seconds."
            ),
        ) from exc
    except SopGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


async def _build_document_response(
    request: Request,
    analysis: SopAnalysis,
    settings: Settings,
    images: list[InputImage],
    prior_usage: TokenUsage | None = None,
    response_format: Literal["file", "json"] = "file",
):
    orchestrator = SopSwarmOrchestrator(settings)
    try:
        sop = await _await_with_optional_timeout(
            asyncio.to_thread(orchestrator.generate_from_analysis, analysis),
            settings.sop_document_timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        logger.warning(
            "SOP generation timed out after %s seconds",
            settings.sop_document_timeout_seconds,
        )
        raise HTTPException(
            status_code=504,
            detail=(
                "The SOP generation request timed out after "
                f"{settings.sop_document_timeout_seconds} seconds."
            ),
        ) from exc
    except SopGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    request.state.token_usage = (prior_usage or TokenUsage()).merge(
        orchestrator.last_token_usage
    )

    builder = DocxBuilder(template_path=settings.template_path)
    try:
        payload = await asyncio.to_thread(builder.build, sop, images)
    except DocumentBuildError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    filename = _slugify_filename(sop.title) or "generated-sop"
    media_type = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )

    if response_format == "json":
        return GeneratedDocumentResponse(
            filename=f"{filename}.docx",
            media_type=media_type,
            content_base64=base64.b64encode(payload).decode("ascii"),
            token_usage=request.state.token_usage.to_payload(),
            analysis=analysis,
        )

    headers = {
        "Content-Disposition": f'attachment; filename="{filename}.docx"',
    }
    return StreamingResponse(
        iter([payload]),
        media_type=media_type,
        headers=headers,
    )


async def _await_with_optional_timeout(
    awaitable: Awaitable[T],
    timeout_seconds: int | None,
) -> T:
    if timeout_seconds is None:
        return await awaitable
    return await asyncio.wait_for(awaitable, timeout=timeout_seconds)


def _slugify_filename(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    cleaned = "".join(
        ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in ascii_value
    )
    collapsed = "-".join(part for part in cleaned.split("-") if part)
    return collapsed.lower()
