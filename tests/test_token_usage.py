from pathlib import Path
from types import SimpleNamespace
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import create_app
from app.core.config import get_settings
from app.schemas.sop import ChunkAnalysis, FactLedger, ParsedInput, SopAnalysis, SopContent, TextChunk
from app.services.docx_builder import DocxBuilder
from app.services.document_parser import DocumentParser
from app.services.token_usage import TokenUsage, collect_token_usage_from_swarm_messages
from app.swarm.sop_flow import SopGenerationError, SopSwarmOrchestrator


def _sample_analysis() -> SopAnalysis:
    return SopAnalysis(
        source_name="incident.pdf",
        incident_summary="Resumen",
        observed_symptoms="Sintomas",
        likely_scope="Alcance",
        business_context="Contexto",
        evidence_quality="Alta",
        key_risks="Riesgos",
        missing_information="Pendientes",
        recommended_resolution_path="Ruta",
        sop_focus_areas="Foco",
        source_summary="Fuente",
    )


def _sample_sop() -> SopContent:
    return SopContent(
        title="SOP demo",
        purpose="Proposito",
        error_description="Descripcion",
        business_impact="Impacto",
        dependencies="Dependencias",
        behavior="Comportamiento",
        actions_and_steps=[],
        observations="Observaciones",
        definitive_solution="Solucion",
        assumptions="Supuestos",
        source_summary="Fuente",
    )


def _override_settings():
    return SimpleNamespace(
        azure_deployment="test-deployment",
        api_version="2024-02-15-preview",
        azure_openai_endpoint="https://example.openai.azure.com",
        azure_openai_api_key="test-key",
        debug_swarm=False,
        sop_analysis_timeout_seconds=240,
        sop_document_timeout_seconds=480,
        azure_openai_timeout_seconds=None,
        legacy_doc_conversion_timeout_seconds=60,
        template_path=None,
    )


def test_collect_token_usage_from_swarm_messages_ignores_non_assistant_messages() -> None:
    usage = collect_token_usage_from_swarm_messages(
        [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "usage_metadata": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            },
            {"role": "tool", "content": "stored"},
            {
                "role": "assistant",
                "usage_metadata": {
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "total_tokens": 10,
                },
            },
        ]
    )

    assert usage == TokenUsage(
        input_tokens=17,
        output_tokens=8,
        total_tokens=25,
        call_count=2,
    )


def test_token_usage_to_headers_exposes_expected_names() -> None:
    headers = TokenUsage(
        input_tokens=11,
        output_tokens=4,
        total_tokens=15,
        call_count=2,
    ).to_headers()

    assert headers == {
        "X-AI-Input-Tokens": "11",
        "X-AI-Output-Tokens": "4",
        "X-AI-Total-Tokens": "15",
        "X-AI-Call-Count": "2",
    }


def test_openapi_exposes_only_generate_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert set(response.json()["paths"].keys()) == {
        "/api/v1/sops/analyze",
        "/api/v1/sops/document",
        "/api/v1/sops/generate",
    }


def test_analyze_endpoint_returns_analysis_and_usage(monkeypatch) -> None:
    async def fake_parse(self, upload, description, *, is_transcript=False):
        return ParsedInput(user_description=description or "demo")

    async def fake_analyze(parsed_input, settings):
        return _sample_analysis(), TokenUsage(
            input_tokens=12,
            output_tokens=6,
            total_tokens=18,
            call_count=1,
        )

    monkeypatch.setattr(DocumentParser, "parse", fake_parse)
    monkeypatch.setattr("app.api.routes.sop._analyze_parsed_input", fake_analyze)

    client = TestClient(create_app())
    client.app.dependency_overrides[get_settings] = _override_settings
    response = client.post("/api/v1/sops/analyze", data={"description": "demo"})

    assert response.status_code == 200
    assert response.json()["analysis"]["incident_summary"] == "Resumen"
    assert response.json()["token_usage"] == {
        "input_tokens": 12,
        "output_tokens": 6,
        "total_tokens": 18,
        "call_count": 1,
    }


def test_generate_endpoint_json_response_combines_analysis_and_document_usage(
    monkeypatch,
) -> None:
    async def fake_parse(self, upload, description, *, is_transcript=False):
        return ParsedInput(user_description=description or "demo")

    async def fake_analyze(parsed_input, settings):
        return _sample_analysis(), TokenUsage(
            input_tokens=12,
            output_tokens=6,
            total_tokens=18,
            call_count=1,
        )

    def fake_generate_from_analysis(self, analysis):
        self.last_token_usage = TokenUsage(
            input_tokens=20,
            output_tokens=8,
            total_tokens=28,
            call_count=1,
        )
        return _sample_sop()

    def fake_build(self, sop, images):
        return b"doc-bytes"

    monkeypatch.setattr(DocumentParser, "parse", fake_parse)
    monkeypatch.setattr("app.api.routes.sop._analyze_parsed_input", fake_analyze)
    monkeypatch.setattr(
        SopSwarmOrchestrator,
        "generate_from_analysis",
        fake_generate_from_analysis,
    )
    monkeypatch.setattr(DocxBuilder, "build", fake_build)

    client = TestClient(create_app())
    client.app.dependency_overrides[get_settings] = _override_settings
    response = client.post(
        "/api/v1/sops/generate?response_format=json",
        data={"description": "demo"},
    )

    assert response.status_code == 200
    assert response.json()["token_usage"]["input_tokens"] == 32
    assert response.json()["token_usage"]["output_tokens"] == 14
    assert response.json()["token_usage"]["total_tokens"] == 46
    assert response.json()["token_usage"]["call_count"] == 2


def test_document_endpoint_json_response_returns_document_usage_only(
    monkeypatch,
) -> None:
    def fake_generate_from_analysis(self, analysis):
        self.last_token_usage = TokenUsage(
            input_tokens=20,
            output_tokens=8,
            total_tokens=28,
            call_count=1,
        )
        return _sample_sop()

    def fake_build(self, sop, images):
        return b"doc-bytes"

    monkeypatch.setattr(
        SopSwarmOrchestrator,
        "generate_from_analysis",
        fake_generate_from_analysis,
    )
    monkeypatch.setattr(DocxBuilder, "build", fake_build)

    client = TestClient(create_app())
    client.app.dependency_overrides[get_settings] = _override_settings
    response = client.post(
        "/api/v1/sops/document?response_format=json",
        json=_sample_analysis().model_dump(),
    )

    assert response.status_code == 200
    assert response.json()["token_usage"] == {
        "input_tokens": 20,
        "output_tokens": 8,
        "total_tokens": 28,
        "call_count": 1,
    }
    assert response.json()["analysis"]["incident_summary"] == "Resumen"


def test_generate_endpoint_passes_is_transcript_flag_to_parser(monkeypatch) -> None:
    captured: dict[str, bool] = {}

    async def fake_parse(self, upload, description, *, is_transcript=False):
        captured["is_transcript"] = is_transcript
        return ParsedInput(user_description=description or "demo")

    async def fake_analyze(parsed_input, settings):
        return _sample_analysis(), TokenUsage()

    def fake_generate_from_analysis(self, analysis):
        self.last_token_usage = TokenUsage()
        return _sample_sop()

    def fake_build(self, sop, images):
        return b"doc-bytes"

    monkeypatch.setattr(DocumentParser, "parse", fake_parse)
    monkeypatch.setattr("app.api.routes.sop._analyze_parsed_input", fake_analyze)
    monkeypatch.setattr(
        SopSwarmOrchestrator,
        "generate_from_analysis",
        fake_generate_from_analysis,
    )
    monkeypatch.setattr(DocxBuilder, "build", fake_build)

    client = TestClient(create_app())
    client.app.dependency_overrides[get_settings] = _override_settings
    response = client.post(
        "/api/v1/sops/generate?response_format=json",
        data={"description": "demo", "is_transcript": "true"},
    )

    assert response.status_code == 200
    assert captured["is_transcript"] is True


def test_analyze_and_document_endpoints_are_available() -> None:
    client = TestClient(create_app())

    assert client.post("/api/v1/sops/analyze").status_code != 404
    assert client.post("/api/v1/sops/document").status_code != 404


def test_analyze_falls_back_when_chunk_consolidation_fails(monkeypatch) -> None:
    chunks = [
        TextChunk(
            chunk_id="chunk-001",
            sequence=1,
            text="texto",
            source_span="chars 0-10",
            char_count=10,
            estimated_tokens=3,
        )
    ]
    chunk_analysis = ChunkAnalysis(
        chunk_id="chunk-001",
        source_span="chars 0-10",
        summary="Resumen del chunk",
    )
    fallback_analysis = _sample_analysis()
    fallback_ledger = FactLedger(
        source_name="incident.pdf",
        chunk_count=1,
        global_summary="Resumen",
        recommended_resolution_path="Ruta",
        sop_focus_areas="Foco",
        source_summary="Fuente",
    )

    class FakeChunker:
        def __init__(self, max_chars, overlap_chars):
            self.max_chars = max_chars
            self.overlap_chars = overlap_chars

        def chunk_parsed_input(self, parsed_input):
            return chunks

    def fake_analyze_chunk(self, parsed_input, chunk):
        return chunk_analysis, TokenUsage(
            input_tokens=5,
            output_tokens=2,
            total_tokens=7,
            call_count=1,
        )

    def fake_consolidate(self, parsed_input, chunk_list, analyses):
        raise SopGenerationError("The chunk consolidation pipeline failed.")

    def fake_fallback(self, parsed_input, chunk_list, analyses):
        return fallback_analysis, fallback_ledger, TokenUsage(
            input_tokens=11,
            output_tokens=4,
            total_tokens=15,
            call_count=1,
        )

    monkeypatch.setattr("app.swarm.sop_flow.Chunker", FakeChunker)
    monkeypatch.setattr(SopSwarmOrchestrator, "_analyze_chunk", fake_analyze_chunk)
    monkeypatch.setattr(
        SopSwarmOrchestrator,
        "_consolidate_chunk_analyses",
        fake_consolidate,
    )
    monkeypatch.setattr(
        SopSwarmOrchestrator,
        "_fallback_analysis_from_chunk_analyses",
        fake_fallback,
    )

    orchestrator = SopSwarmOrchestrator.__new__(SopSwarmOrchestrator)
    orchestrator.settings = SimpleNamespace(
        analysis_chunk_max_chars=12000,
        analysis_chunk_overlap_chars=1200,
    )
    orchestrator.last_token_usage = TokenUsage()
    orchestrator.last_fact_ledger = None

    analysis = orchestrator.analyze(ParsedInput(user_description="demo"))

    assert analysis == fallback_analysis
    assert orchestrator.last_fact_ledger == fallback_ledger
    assert orchestrator.last_token_usage == TokenUsage(
        input_tokens=16,
        output_tokens=6,
        total_tokens=22,
        call_count=2,
    )
