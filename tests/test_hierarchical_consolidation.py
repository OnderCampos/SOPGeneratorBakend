import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.sop import ChunkAnalysis, FactLedger, ParsedInput, SopAnalysis, TextChunk
from app.swarm.sop_flow import SopSwarmOrchestrator, TokenUsage


def _sample_analysis(summary: str = "summary") -> SopAnalysis:
    return SopAnalysis(
        source_name="test.txt",
        incident_summary=summary,
        observed_symptoms="symptoms",
        likely_scope="scope",
        business_context="context",
        evidence_quality="high",
        key_risks="none",
        missing_information="none",
        recommended_resolution_path="path",
        sop_focus_areas="focus",
        source_summary="source summary",
    )


def test_consolidate_two_or_fewer_chunks() -> None:
    # Set up mock orchestrator settings
    settings = MagicMock()
    settings.azure_deployment = "test-deployment"
    settings.api_version = "2024-02-15-preview"
    settings.azure_openai_endpoint = "https://example.openai.azure.com"
    settings.azure_openai_api_key = "test-key"
    settings.azure_openai_timeout_seconds = 10
    
    with patch("app.swarm.sop_flow.AzureChatOpenAI"), patch("app.swarm.sop_flow.Swarm"):
        orchestrator = SopSwarmOrchestrator(settings)
    
    # Mock single step consolidation method
    expected_analysis = _sample_analysis("Merged Summary")
    expected_ledger = FactLedger(
        source_name="test.txt",
        chunk_count=2,
        facts=[],
        missing_information=[],
        global_summary="Global Summary",
        recommended_resolution_path="path",
        sop_focus_areas="focus",
        source_summary="source summary",
    )
    expected_usage = TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, call_count=1)
    
    orchestrator._consolidate_chunk_analyses_single_step = MagicMock(
        return_value=(expected_analysis, expected_ledger, expected_usage)
    )
    
    # Create parsed input and chunk lists
    parsed_input = ParsedInput(filename="test.txt")
    chunks = [MagicMock(spec=TextChunk), MagicMock(spec=TextChunk)]
    chunk_analyses = [
        ChunkAnalysis(chunk_id="c1", source_span="1", summary="s1"),
        ChunkAnalysis(chunk_id="c2", source_span="2", summary="s2")
    ]
    
    # Run consolidate_chunk_analyses with 2 items
    with patch("time.sleep") as mock_sleep:
        analysis, ledger, usage = orchestrator.consolidate_chunk_analyses(
            parsed_input,
            chunks,
            chunk_analyses
        )
        
        # Verify single step consolidation was called directly
        orchestrator._consolidate_chunk_analyses_single_step.assert_called_once_with(
            parsed_input,
            chunks,
            chunk_analyses
        )
        assert analysis == expected_analysis
        assert ledger == expected_ledger
        assert usage == expected_usage
        # Initial cooldown sleep is 3.0s (1 time)
        assert mock_sleep.call_count == 1


def test_consolidate_four_chunks_hierarchically() -> None:
    settings = MagicMock()
    settings.azure_deployment = "test-deployment"
    settings.api_version = "2024-02-15-preview"
    settings.azure_openai_endpoint = "https://example.openai.azure.com"
    settings.azure_openai_api_key = "test-key"
    settings.azure_openai_timeout_seconds = 10
    
    with patch("app.swarm.sop_flow.AzureChatOpenAI"), patch("app.swarm.sop_flow.Swarm"):
        orchestrator = SopSwarmOrchestrator(settings)
    
    parsed_input = ParsedInput(filename="test.txt")
    chunks = [MagicMock(spec=TextChunk)] * 4
    chunk_analyses = [
        ChunkAnalysis(chunk_id="c1", source_span="1", summary="s1"),
        ChunkAnalysis(chunk_id="c2", source_span="2", summary="s2"),
        ChunkAnalysis(chunk_id="c3", source_span="3", summary="s3"),
        ChunkAnalysis(chunk_id="c4", source_span="4", summary="s4")
    ]
    
    # Mocks return values for consolidated ledger and analysis
    analysis_step1 = _sample_analysis("AB")
    ledger_step1 = FactLedger(
        source_name="test.txt",
        chunk_count=4,
        global_summary="AB summary",
        facts=[],
        missing_information=[],
        recommended_resolution_path="path",
        sop_focus_areas="focus",
        source_summary="source summary",
    )
    
    analysis_step2 = _sample_analysis("CD")
    ledger_step2 = FactLedger(
        source_name="test.txt",
        chunk_count=4,
        global_summary="CD summary",
        facts=[],
        missing_information=[],
        recommended_resolution_path="path",
        sop_focus_areas="focus",
        source_summary="source summary",
    )
    
    analysis_final = _sample_analysis("ABCD final")
    ledger_final = FactLedger(
        source_name="test.txt",
        chunk_count=4,
        global_summary="ABCD final summary",
        facts=[],
        missing_information=[],
        recommended_resolution_path="path",
        sop_focus_areas="focus",
        source_summary="source summary",
    )
    
    usage = TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, call_count=1)
    
    # We call _consolidate_chunk_analyses_single_step 3 times total:
    # 1. pair [c1, c2] -> analysis_step1, ledger_step1
    # 2. pair [c3, c4] -> analysis_step2, ledger_step2
    # 3. pair [merged-c1-c2, merged-c3-c4] -> analysis_final, ledger_final
    orchestrator._consolidate_chunk_analyses_single_step = MagicMock(
        side_effect=[
            (analysis_step1, ledger_step1, usage),
            (analysis_step2, ledger_step2, usage),
            (analysis_final, ledger_final, usage)
        ]
    )
    
    with patch("time.sleep") as mock_sleep:
        analysis, ledger, total_usage = orchestrator.consolidate_chunk_analyses(
            parsed_input,
            chunks,
            chunk_analyses
        )
        
        # Verify it was called exactly 3 times
        assert orchestrator._consolidate_chunk_analyses_single_step.call_count == 3
        assert analysis == analysis_final
        assert ledger == ledger_final
        # Cumulative tokens should be sum of 3 calls: 15 * 3 = 45
        assert total_usage.total_tokens == 45
        
        # Calls to sleep:
        # - 1 cooldown sleep (3s) at start
        # - 3 sleep(1.5s) inside the loop before each consolidation
        assert mock_sleep.call_count == 4
