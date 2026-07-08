from __future__ import annotations

import json
import logging
import re
from textwrap import dedent
from typing import Any

from langchain_openai import AzureChatOpenAI
from pydantic import ValidationError
from swarm import Agent, Swarm
from swarm.types import Result

from app.core.config import Settings
from app.schemas.sop import (
    ChunkAnalysis,
    ChunkFact,
    FactEvidence,
    FactLedger,
    FactLedgerFact,
    LedgerConflict,
    LedgerGap,
    ParsedInput,
    ResolutionStep,
    SopAnalysis,
    SopContent,
    TextChunk,
)
from app.services.chunker import Chunker
from app.services.llmops_logging import LLMOpsLogger
from app.services.token_usage import TokenUsage, collect_token_usage_from_swarm_messages
from app.swarm.azure_swarm_adapter import AzureSwarmClient

logger = logging.getLogger(__name__)


SOP_BASE_PROMPT = dedent(
    """
    Role:
    You are a senior SAP consultant and an L1.5/L2 AMS support engineer.

    Primary goal:
    Produce the textual content of a production-ready SOP for the incident using the provided evidence and careful support-engineering judgment.

    Source-of-truth rules:
    - Treat the user description, extracted text, and extracted warnings as the primary evidence.
    - Use prior SAP/AMS knowledge only to interpret the evidence and fill operational gaps safely.
    - Normalize obvious OCR truncations or partial names when the context is clear. For example, if the source says `Softe`, interpret it as `Softtek`.
    - Do not invent screenshots, ticket numbers, approvals, system values, or remediation details that are not grounded in the evidence unless they are explicitly labeled as assumptions.
    - If evidence is incomplete, keep the SOP useful by stating the uncertainty clearly in `assumptions` or `observations`.

    Writing standards:
    - Optimize for actionability, clarity, and deep operational precision. DO NOT be academic. Reflect real-world execution.
    - Write for a support engineer who may be new to this specific incident.
    - Prefer concrete technical instructions (exact transactions, DB tables, API endpoints) over generic guidance.
    - Keep all prompt-facing reasoning and instructions in English, but write every output field value in Spanish.
    - Use neutral, professional Spanish suitable for an operational SOP in Latin America.
    - Use technical, concise language with no marketing phrasing and no meta commentary about prompts, tools, templates, or document generation.
    - Keep the SOP reusable for future incidents of the same type.

    Content requirements:
    - `title`: short, searchable, incident-specific, and in Spanish.
    - `purpose`: explain when to use this SOP and what outcome it enables.
    - `error_description`: summarize the issue, symptoms, trigger conditions, and affected process.
    - `business_impact`: describe operational impact, urgency, and who or what is affected.
    - `dependencies`: list required systems, transactions, roles, data inputs, approvals, or prerequisites.
    - `behavior`: explain observed behavior, expected behavior, and notable patterns or constraints.
    - `actions_and_steps`: provide sequential execution steps that a support engineer can follow without guessing.
    - `observations`: capture caveats, risks, edge cases, warnings, escalation triggers, and evidence notes.
    - `definitive_solution`: describe the durable fix or best available remediation approach.
    - `assumptions`: include only assumptions required to make the SOP executable.
    - `source_summary`: summarize the evidence used to create the SOP.

    Required document structure in the final Spanish document:
    - 1. Propósito del Documento
    - 2. Descripción del Error
    - 2.1 Describir el error encontrado
    - 2.2 Impacto en el negocio
    - 3. Dependencias
    - 4. Errores Presentados durante la Operación
    - 4.1 Comportamiento
    - 4.2 Acciones y pasos a seguir
    - 4.3 Observaciones
    - 4.4 Solución definitiva

    Formatting rules for field values:
    - Do not repeat section numbers, subsection numbers, headings, or labels inside field values.
    - Do not include lines such as "1.", "2.1", "Propósito del Documento", or "Impacto en el negocio" inside the corresponding content fields.
    - Write `purpose`, `error_description`, `business_impact`, `behavior`, `observations`, `definitive_solution`, and `source_summary` as clean paragraphs or concise bullet lists only when needed.
    - Write `dependencies` as either a compact paragraph or a clean bullet list without extra numbering.
    - Do not insert decorative spacing, tabular spacing, or one-word-per-column formatting.
    - Preserve natural sentence flow and standard punctuation.

    Step quality bar:
    - Every step must clearly say what to do, where to do it, how to do it, how to validate it, and what result to expect.
    - Explicitly define critical validations before moving to the next step.
    - Include specific SAP system, module, transaction, or platform when known.
    - Detail exceptions (what to do if something fails during the step).
    - Detail decisions (conditional branching logic: IF X happens, THEN do Y).
    - Avoid filler, duplicate steps, and vague academic phrases such as "check the issue" or "fix the error."
    - Keep the SOP concise enough to be operationally usable: prefer 6 to 10 high-value steps unless the evidence clearly requires more.
    - Keep step titles at the macro-action level. Put sub-actions inside `instructions` instead of turning each sentence into a separate step.
    - Never create standalone steps whose content is only a label, a validation sentence, an expected-result sentence, or a continuation fragment.
    - Keep each field focused; avoid repeating the same explanation across multiple fields.
    """
).strip()

SOP_OUTPUT_CONTRACT = dedent(
    """
    Output contract:
    - Produce content that fits the `SopContent` schema exactly.
    - Required top-level fields: title, purpose, error_description, business_impact, dependencies, behavior, actions_and_steps, observations, definitive_solution, assumptions, source_summary.
    - Each step object must contain exactly these fields: title, system_or_transaction, instructions, validations, expected_result, exceptions, decisions.
    - `actions_and_steps` must be a JSON array. Do not return it as prose, markdown, or a numbered list.
    - Every item inside `actions_and_steps` must be a JSON object with exactly these keys: title, system_or_transaction, instructions, validations, expected_result, exceptions, decisions.
    - `actions_and_steps` should normally contain 4 to 10 high-value macro steps. Do not split one logical procedure into dozens of micro-steps.
    - Every step field must be non-empty. If an exact transaction is unknown, use the best grounded platform or operational area instead of leaving the field blank.
    - Example:
      [
        {
          "title": "Validar error en SAP",
          "system_or_transaction": "SAP VA01",
          "instructions": "Ingresar a la transaccion, reproducir el escenario y capturar el mensaje exacto.",
          "validations": "Confirmar que el mensaje coincide con el incidente reportado.",
          "expected_result": "El error queda identificado con contexto suficiente para continuar.",
          "exceptions": "Si VA01 no responde, verificar conexion al servidor central.",
          "decisions": "Si el error es de autorizacion, escalar al equipo de accesos."
        }
      ]
    """
).strip()

ANALYSIS_OUTPUT_CONTRACT = dedent(
    """
    Output contract:
    - Produce content that fits the `SopAnalysis` schema exactly.
    - Required fields: source_name, incident_summary, observed_symptoms, likely_scope, business_context, evidence_quality, key_risks, missing_information, recommended_resolution_path, sop_focus_areas, source_summary.
    - Every field must be specific, technically useful, and grounded in the available evidence.
    - Write every field value in Spanish.
    """
).strip()

CHUNK_ANALYSIS_OUTPUT_CONTRACT = dedent(
    """
    Output contract:
    - Produce content that fits the `ChunkAnalysis` schema exactly.
    - Required fields: chunk_id, source_span, summary, facts, missing_information, confidence_note.
    - `facts` must be a JSON array of `ChunkFact` objects.
    - Keep facts atomic, evidence-grounded, and written in Spanish.
    - Prefer 4 to 12 high-value facts per chunk rather than repeating the same point.
    """
).strip()

STEP_REPAIR_OUTPUT_CONTRACT = dedent(
    """
    Output contract:
    - Return only the repaired `actions_and_steps` payload.
    - `actions_and_steps` must be a JSON array of step objects.
    - Each step object must contain exactly these keys: title, system_or_transaction, instructions, validations, expected_result, exceptions, decisions.
    - Keep the repaired list between 4 and 10 macro steps unless the evidence clearly requires fewer.
    - Every step field must be non-empty and written in Spanish.
    """
).strip()


class SopGenerationError(RuntimeError):
    """Raised when the SOP generation pipeline cannot return a valid payload."""


STEP_TEXT_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:(?:\d+[.)]\s*)?T[íi]tulo del paso:|Paso\s+\d+\s*:)\s*(?P<title>.*?)"
    r"\s*\nSistema o transacci[oó]n:\s*(?P<system>.*?)"
    r"\s*\nInstrucciones:\s*(?P<instructions>.*?)"
    r"\s*\nValidaciones:\s*(?P<validations>.*?)"
    r"\s*\nResultado esperado:\s*(?P<expected>.*?)"
    r"(?:\s*\nExcepciones:\s*(?P<exceptions>.*?))?"
    r"(?:\s*\nDecisiones(?: \([^)]+\))?:\s*(?P<decisions>.*?))?"
    r"(?=\n\s*(?:(?:\d+[.)]\s*)?T[íi]tulo del paso:|Paso\s+\d+\s*:)|\Z)",
re.DOTALL,
)

STEP_LABEL_PATTERN = re.compile(
    r"^(?:sistema\s*/?\s*transacci[oó]n|sistema\s+o\s+transacci[oó]n|"
    r"instrucciones|validaciones|validaci[oó]n|resultado\s+esperado|"
    r"excepciones|decisiones(?: \([^)]+\))?)\s*:?\s*$",
    re.IGNORECASE,
)

MAX_RECOMMENDED_STEPS = 10
MAX_ALLOWED_STEPS_BEFORE_REPAIR = 12


def _strip_code_fences(payload: str) -> str:
    fenced_match = re.match(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", payload, re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    return payload.strip()


def _split_step_lines(payload: str) -> list[str]:
    normalized = payload.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    parts = re.split(
        r"(?:^|\n)\s*(?:\d+[.)]\s+|[-*]\s+|Paso\s+\d+\s*:)",
        normalized,
    )
    steps = [part.strip(" \n\t-") for part in parts if part.strip(" \n\t-")]
    if len(steps) <= 1:
        return [normalized]
    return steps


def _empty_step() -> dict[str, str]:
    return {
        "title": "",
        "system_or_transaction": "",
        "instructions": "",
        "validations": "",
        "expected_result": "",
        "exceptions": "",
        "decisions": "",
    }


def _append_step_value(step: dict[str, str], key: str, value: str) -> None:
    cleaned = value.strip()
    if not cleaned:
        return
    if step[key]:
        step[key] = f"{step[key]}\n{cleaned}"
    else:
        step[key] = cleaned


def _step_has_content(step: dict[str, str]) -> bool:
    return any(value.strip() for value in step.values())


def _parse_labeled_step_field(fragment: str) -> tuple[str, str] | None:
    normalized = fragment.strip()
    field_patterns = {
        "title": r"^(?:t[íi]tulo del paso|step title|title)\s*:?\s*(.*)$",
        "system_or_transaction": (
            r"^(?:sistema\s*/?\s*transacci[oó]n|sistema\s+o\s+transacci[oó]n|"
            r"system(?:\s+or)?\s+transaction)\s*:?\s*(.*)$"
        ),
        "instructions": r"^(?:instrucciones|instructions?)\s*:?\s*(.*)$",
        "validations": r"^(?:validaciones|validaci[oó]n|validations?)\s*:?\s*(.*)$",
        "expected_result": (
            r"^(?:resultado\s+esperado|expected\s+result|resultado)\s*:?\s*(.*)$"
        ),
        "exceptions": r"^(?:excepciones|exceptions?)\s*:?\s*(.*)$",
        "decisions": r"^(?:decisiones(?: \([^)]+\))?|decisions?)\s*:?\s*(.*)$",
    }

    for field_name, pattern in field_patterns.items():
        match = re.match(pattern, normalized, re.IGNORECASE)
        if match:
            return field_name, match.group(1).strip()
    return None


def _parse_step_fragments(fragments: list[str]) -> list[dict[str, str]]:
    tokens: list[tuple[bool, str]] = []
    for fragment in fragments:
        normalized_fragment = _strip_code_fences(fragment).replace("\r\n", "\n")
        for raw_line in normalized_fragment.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            numbered = bool(
                re.match(r"^\d+[.)]\s*", line)
                or re.match(r"^Paso\s+\d+\s*[:.)-]?\s*", line, re.IGNORECASE)
            )
            cleaned = re.sub(r"^\d+[.)]\s*", "", line)
            cleaned = re.sub(
                r"^Paso\s+\d+\s*[:.)-]?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()
            if cleaned:
                tokens.append((numbered, cleaned))

    steps: list[dict[str, str]] = []
    current_step: dict[str, str] | None = None
    current_field: str | None = None

    for numbered, token in tokens:
        labeled_field = _parse_labeled_step_field(token)

        if labeled_field:
            field_name, field_value = labeled_field
            if current_step is None:
                current_step = _empty_step()

            if field_name == "title":
                if _step_has_content(current_step):
                    steps.append(current_step)
                    current_step = _empty_step()
                _append_step_value(current_step, "title", field_value or "Paso")
                current_field = None
                continue

            if field_value:
                _append_step_value(current_step, field_name, field_value)
            current_field = field_name
            continue

        if current_step is None:
            current_step = _empty_step()

        if current_field in {"instructions", "validations", "expected_result", "exceptions", "decisions"}:
            _append_step_value(current_step, current_field, token)
            continue

        if numbered and _step_has_content(current_step):
            steps.append(current_step)
            current_step = _empty_step()

        if not current_step["title"]:
            _append_step_value(current_step, "title", token)
        else:
            _append_step_value(current_step, "instructions", token)
            current_field = "instructions"

    if current_step and _step_has_content(current_step):
        steps.append(current_step)

    return steps


def _parse_unstructured_steps_text(payload: str) -> list[dict[str, str]]:
    steps = _parse_step_fragments(_split_step_lines(payload))

    for index, step in enumerate(steps, start=1):
        if not step["title"]:
            step["title"] = f"Paso {index}"
        if not step["instructions"]:
            step["instructions"] = step["title"]

    if not steps:
        raise ValueError("`actions_and_steps` could not be parsed from the model output.")

    return steps


def _parse_actions_and_steps_text(payload: str) -> list[dict[str, str]]:
    normalized_payload = _strip_code_fences(payload)
    matches = list(STEP_TEXT_PATTERN.finditer(normalized_payload))
    if not matches:
        return _parse_unstructured_steps_text(normalized_payload)

    steps: list[dict[str, str]] = []
    for match in matches:
        steps.append(
            {
                "title": match.group("title").strip(),
                "system_or_transaction": match.group("system").strip(),
                "instructions": match.group("instructions").strip(),
                "validations": match.group("validations").strip(),
                "expected_result": match.group("expected").strip(),
                "exceptions": (match.group("exceptions") or "").strip(),
                "decisions": (match.group("decisions") or "").strip(),
            }
        )

    return steps


def _parse_actions_and_steps_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, str):
        payload = _strip_code_fences(payload)
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return _parse_actions_and_steps_text(payload)

    if isinstance(payload, dict):
        for key in ("actions_and_steps", "steps", "items", "data"):
            if key in payload:
                payload = payload[key]
                break

    if not isinstance(payload, list):
        raise ValueError("`actions_and_steps` must be a JSON array.")

    normalized_steps: list[dict[str, Any]] = []
    if payload and all(isinstance(step, ResolutionStep) for step in payload):
        return [step.model_dump() for step in payload]
    if payload and all(isinstance(step, str) for step in payload):
        return _parse_step_fragments(payload)

    for index, step in enumerate(payload, start=1):
        if isinstance(step, ResolutionStep):
            normalized_steps.append(step.model_dump())
            continue
        if isinstance(step, str):
            normalized_steps.append(
                {
                    "title": f"Paso {index}",
                    "system_or_transaction": "",
                    "instructions": step.strip(),
                    "validations": "",
                    "expected_result": "",
                    "exceptions": "",
                    "decisions": "",
                }
            )
            continue

        if not isinstance(step, dict):
            raise ValueError(f"`actions_and_steps[{index}]` must be a JSON object.")

        normalized_steps.append(
            {
                "title": str(
                    step.get("title")
                    or step.get("step_title")
                    or step.get("name")
                    or f"Paso {index}"
                ).strip(),
                "system_or_transaction": str(
                    step.get("system_or_transaction")
                    or step.get("system")
                    or step.get("transaction")
                    or step.get("module")
                    or ""
                ).strip(),
                "instructions": str(
                    step.get("instructions")
                    or step.get("description")
                    or step.get("details")
                    or step.get("action")
                    or ""
                ).strip(),
                "validations": str(
                    step.get("validations")
                    or step.get("validation")
                    or step.get("checks")
                    or ""
                ).strip(),
                "expected_result": str(
                    step.get("expected_result")
                    or step.get("expected")
                    or step.get("result")
                    or step.get("outcome")
                    or ""
                ).strip(),
                "exceptions": str(
                    step.get("exceptions")
                    or step.get("exception")
                    or step.get("errores")
                    or step.get("errors")
                    or ""
                ).strip(),
                "decisions": str(
                    step.get("decisions")
                    or step.get("decision")
                    or step.get("condiciones")
                    or step.get("conditions")
                    or ""
                ).strip(),
            }
        )

    return normalized_steps


def _stringify_step_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _normalize_step_objects(steps: list[Any]) -> list[ResolutionStep]:
    normalized_steps: list[ResolutionStep] = []

    for index, step in enumerate(steps, start=1):
        if isinstance(step, ResolutionStep):
            candidate = step
        elif isinstance(step, dict):
            candidate = ResolutionStep(
                title=_stringify_step_field(step.get("title") or f"Paso {index}"),
                system_or_transaction=_stringify_step_field(
                    step.get("system_or_transaction")
                ),
                instructions=_stringify_step_field(step.get("instructions")),
                validations=_stringify_step_field(step.get("validations")),
                expected_result=_stringify_step_field(step.get("expected_result")),
                exceptions=_stringify_step_field(step.get("exceptions")),
                decisions=_stringify_step_field(step.get("decisions")),
            )
        else:
            raise ValueError(f"Unsupported step payload type: {type(step)!r}")

        normalized_steps.append(
            ResolutionStep(
                title=candidate.title.strip() or f"Paso {index}",
                system_or_transaction=candidate.system_or_transaction.strip(),
                instructions=candidate.instructions.strip(),
                validations=candidate.validations.strip(),
                expected_result=candidate.expected_result.strip(),
                exceptions=candidate.exceptions.strip(),
                decisions=candidate.decisions.strip(),
            )
        )

    return normalized_steps


def _step_missing_fields(step: ResolutionStep) -> int:
    return sum(
        not value.strip()
        for value in (
            step.system_or_transaction,
            step.instructions,
            step.validations,
            step.expected_result,
            step.exceptions,
            step.decisions,
        )
    )


def _step_title_is_invalid(title: str) -> bool:
    normalized = title.strip()
    if not normalized:
        return True
    if STEP_LABEL_PATTERN.match(normalized):
        return True
    if normalized.lower().startswith(("• ", "- ")):
        return True
    return False


def _steps_require_repair(steps: list[ResolutionStep]) -> bool:
    if not steps:
        return True
    if len(steps) > MAX_ALLOWED_STEPS_BEFORE_REPAIR:
        return True

    incomplete_steps = sum(_step_missing_fields(step) >= 2 for step in steps)
    invalid_titles = sum(_step_title_is_invalid(step.title) for step in steps)

    return (
        incomplete_steps >= max(2, len(steps) // 3)
        or invalid_titles > 0
    )


def _coerce_confidence(value: Any, default: float = 0.5) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, numeric))


def _stringify_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    cleaned = str(value).strip()
    return [cleaned] if cleaned else []


def _coerce_fact_category(value: Any) -> str:
    allowed = {
        "incident_summary",
        "symptom",
        "scope",
        "business_context",
        "risk",
        "dependency",
        "constraint",
        "resolution_hint",
        "validation",
        "system",
        "transaction",
        "observation",
        "missing_info",
    }
    normalized = str(value or "").strip().lower()
    return normalized if normalized in allowed else "observation"


def _coerce_importance(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"low", "medium", "high"} else "medium"


def _coerce_status(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"supported", "tentative", "conflicted"} else "supported"


def _normalize_chunk_fact_objects(facts: list[Any] | None) -> list[ChunkFact]:
    normalized: list[ChunkFact] = []
    for fact in facts or []:
        if isinstance(fact, ChunkFact):
            normalized.append(fact)
            continue
        if isinstance(fact, str):
            normalized.append(
                ChunkFact(
                    category="observation",
                    statement=fact.strip(),
                    confidence=0.5,
                )
            )
            continue
        if not isinstance(fact, dict):
            continue
        statement = str(fact.get("statement") or fact.get("fact") or "").strip()
        if not statement:
            continue
        normalized.append(
            ChunkFact(
                category=_coerce_fact_category(fact.get("category")),
                statement=statement,
                confidence=_coerce_confidence(fact.get("confidence")),
                importance=_coerce_importance(fact.get("importance")),
                systems=_stringify_list(fact.get("systems")),
                tags=_stringify_list(fact.get("tags")),
                evidence_snippets=_stringify_list(
                    fact.get("evidence_snippets") or fact.get("evidence")
                ),
                notes=str(fact.get("notes") or "").strip(),
            )
        )
    return normalized


def _normalize_fact_evidence_objects(
    evidence: list[Any] | None,
    *,
    fallback_chunk_id: str = "",
    fallback_source_span: str = "",
) -> list[FactEvidence]:
    normalized: list[FactEvidence] = []
    for item in evidence or []:
        if isinstance(item, FactEvidence):
            normalized.append(item)
            continue
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                normalized.append(
                    FactEvidence(
                        chunk_id=fallback_chunk_id,
                        excerpt=cleaned,
                        source_span=fallback_source_span,
                        confidence=0.5,
                    )
                )
            continue
        if not isinstance(item, dict):
            continue
        excerpt = str(item.get("excerpt") or item.get("text") or "").strip()
        if not excerpt:
            continue
        normalized.append(
            FactEvidence(
                chunk_id=str(item.get("chunk_id") or fallback_chunk_id).strip(),
                excerpt=excerpt,
                source_span=str(item.get("source_span") or fallback_source_span).strip(),
                confidence=_coerce_confidence(item.get("confidence")),
            )
        )
    return normalized


def _normalize_fact_ledger_fact_objects(facts: list[Any] | None) -> list[FactLedgerFact]:
    normalized: list[FactLedgerFact] = []
    for index, fact in enumerate(facts or [], start=1):
        if isinstance(fact, FactLedgerFact):
            normalized.append(fact)
            continue
        if not isinstance(fact, dict):
            continue
        statement = str(fact.get("statement") or fact.get("fact") or "").strip()
        if not statement:
            continue
        normalized.append(
            FactLedgerFact(
                fact_id=str(fact.get("fact_id") or f"fact_{index:03d}").strip(),
                category=_coerce_fact_category(fact.get("category")),
                statement=statement,
                normalized_value=str(fact.get("normalized_value") or "").strip(),
                confidence=_coerce_confidence(fact.get("confidence")),
                importance=_coerce_importance(fact.get("importance")),
                status=_coerce_status(fact.get("status")),
                supported_by_chunks=_stringify_list(fact.get("supported_by_chunks")),
                contradicted_by_chunks=_stringify_list(fact.get("contradicted_by_chunks")),
                evidence=_normalize_fact_evidence_objects(fact.get("evidence")),
                systems=_stringify_list(fact.get("systems")),
                tags=_stringify_list(fact.get("tags")),
                notes=str(fact.get("notes") or "").strip(),
            )
        )
    return normalized


def _normalize_ledger_conflict_objects(conflicts: list[Any] | None) -> list[LedgerConflict]:
    normalized: list[LedgerConflict] = []
    for index, conflict in enumerate(conflicts or [], start=1):
        if isinstance(conflict, LedgerConflict):
            normalized.append(conflict)
            continue
        if not isinstance(conflict, dict):
            continue
        topic = str(conflict.get("topic") or "").strip()
        description = str(conflict.get("description") or "").strip()
        if not topic or not description:
            continue
        normalized.append(
            LedgerConflict(
                conflict_id=str(conflict.get("conflict_id") or f"conflict_{index:03d}").strip(),
                topic=topic,
                description=description,
                related_fact_ids=_stringify_list(conflict.get("related_fact_ids")),
                chunk_ids=_stringify_list(conflict.get("chunk_ids")),
                severity=_coerce_importance(conflict.get("severity")),
                resolution_guidance=str(conflict.get("resolution_guidance") or "").strip(),
            )
        )
    return normalized


def _normalize_ledger_gap_objects(gaps: list[Any] | None) -> list[LedgerGap]:
    normalized: list[LedgerGap] = []
    for index, gap in enumerate(gaps or [], start=1):
        if isinstance(gap, LedgerGap):
            normalized.append(gap)
            continue
        if isinstance(gap, str):
            cleaned = gap.strip()
            if cleaned:
                normalized.append(
                    LedgerGap(
                        gap_id=f"gap_{index:03d}",
                        question=cleaned,
                        reason="Information is missing from the source evidence.",
                    )
                )
            continue
        if not isinstance(gap, dict):
            continue
        question = str(gap.get("question") or gap.get("statement") or "").strip()
        if not question:
            continue
        normalized.append(
            LedgerGap(
                gap_id=str(gap.get("gap_id") or f"gap_{index:03d}").strip(),
                question=question,
                reason=str(gap.get("reason") or "").strip() or "Information is missing from the source evidence.",
                importance=_coerce_importance(gap.get("importance")),
                related_chunks=_stringify_list(gap.get("related_chunks")),
            )
        )
    return normalized


class SopSwarmOrchestrator:
    def __init__(self, settings: Settings):
        chat_model = AzureChatOpenAI(
            azure_deployment=settings.azure_deployment,
            api_version=settings.api_version,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            temperature=0,
            timeout=(settings.azure_openai_timeout_seconds or None),
        )
        self.client = Swarm(
            client=AzureSwarmClient(
                chat_model,
                llmops_logger=LLMOpsLogger.from_settings(settings),
            )
        )
        self.settings = settings
        self.last_token_usage = TokenUsage()
        self.last_fact_ledger: FactLedger | None = None

    def analyze(self, parsed_input: ParsedInput) -> SopAnalysis:
        total_usage = TokenUsage()
        self.last_fact_ledger = None

        chunker = Chunker(
            max_chars=getattr(self.settings, "analysis_chunk_max_chars", 12000),
            overlap_chars=getattr(self.settings, "analysis_chunk_overlap_chars", 1200),
        )
        chunks = chunker.chunk_parsed_input(parsed_input)
        chunk_analyses: list[ChunkAnalysis] = []

        for chunk in chunks:
            chunk_analysis, usage = self.analyze_chunk(parsed_input, chunk)
            chunk_analyses.append(chunk_analysis)
            total_usage = total_usage.merge(usage)

        try:
            analysis, ledger, usage = self.consolidate_chunk_analyses(
                parsed_input,
                chunks,
                chunk_analyses,
            )
        except SopGenerationError as exc:
            logger.warning(
                "Chunk consolidation failed; attempting compact fallback analysis.",
                exc_info=exc,
            )
            analysis, ledger, usage = self._fallback_analysis_from_chunk_analyses(
                parsed_input,
                chunks,
                chunk_analyses,
            )
        total_usage = total_usage.merge(usage)
        self.last_token_usage = total_usage
        self.last_fact_ledger = ledger
        return analysis

    def analyze_chunk(
        self,
        parsed_input: ParsedInput,
        chunk: TextChunk,
        previous_chunk_analysis: ChunkAnalysis | None = None,
    ) -> tuple[ChunkAnalysis, TokenUsage]:
        chunk_agent: Agent
        completion_agent: Agent

        def submit_chunk_analysis(
            chunk_id: str,
            source_span: str,
            summary: str,
            facts: list[ChunkFact] | None = None,
            missing_information: list[str] | None = None,
            confidence_note: str = "",
        ) -> Result:
            payload = ChunkAnalysis(
                chunk_id=chunk_id or chunk.chunk_id,
                source_span=source_span or chunk.source_span,
                summary=summary,
                facts=_normalize_chunk_fact_objects(facts),
                missing_information=_stringify_list(missing_information),
                confidence_note=confidence_note.strip(),
            )
            return Result(
                value="Chunk analysis stored.",
                agent=completion_agent,
                context_variables={
                    "chunk_analysis_json": json.dumps(payload.model_dump(), ensure_ascii=False)
                },
            )

        chunk_agent = Agent(
            name="Chunk Analyst",
            model=self.settings.azure_deployment,
            instructions=self._chunk_analysis_instructions(),
            functions=[submit_chunk_analysis],
            tool_choice="required",
        )
        completion_agent = Agent(
            name="Chunk Analysis Completion",
            model=self.settings.azure_deployment,
            instructions=(
                "The chunk analysis has already been finalized. Reply with a short "
                "confirmation and do not call any tools."
            ),
        )

        try:
            response = self.client.run(
                agent=chunk_agent,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_chunk_analysis_user_message(
                            parsed_input, chunk, previous_chunk_analysis
                        ),
                    }
                ],
                context_variables=self._build_chunk_analysis_context(
                    parsed_input, chunk, previous_chunk_analysis
                ),
                max_turns=4,
                debug=self.settings.debug_swarm,
            )
        except Exception as exc:
            logger.exception("Chunk analysis failed during swarm execution", exc_info=exc)
            raise SopGenerationError("The chunk analysis pipeline failed.") from exc

        usage = collect_token_usage_from_swarm_messages(response.messages)
        chunk_analysis_json = response.context_variables.get("chunk_analysis_json")
        if not chunk_analysis_json:
            raise SopGenerationError("The chunk analysis pipeline did not return a chunk payload.")

        try:
            return ChunkAnalysis.model_validate_json(chunk_analysis_json), usage
        except ValidationError as exc:
            logger.exception("Chunk analysis payload failed validation", exc_info=exc)
            raise SopGenerationError("The generated chunk analysis payload was invalid.") from exc

    def consolidate_chunk_analyses(
        self,
        parsed_input: ParsedInput,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> tuple[SopAnalysis, FactLedger, TokenUsage]:
        if not chunk_analyses:
            raise SopGenerationError("No chunk analyses to consolidate.")

        import time

        # 1. Ventana de enfriamiento inicial
        logger.info("Esperando cooldown de 3 segundos antes de iniciar la consolidación para liberar Rate Limits...")
        time.sleep(3.0)

        # Si son 2 o menos, consolidación directa en un solo paso
        if len(chunk_analyses) <= 2:
            return self._consolidate_chunk_analyses_single_step(
                parsed_input,
                chunks,
                chunk_analyses,
            )

        # 2. Consolidación Jerárquica (reducción por parejas)
        logger.info(
            "Iniciando consolidación jerárquica de %d análisis de chunks...",
            len(chunk_analyses),
        )
        current_list = list(chunk_analyses)
        total_usage = TokenUsage()
        last_analysis: SopAnalysis | None = None
        last_ledger: FactLedger | None = None
        step = 1

        while len(current_list) > 1:
            next_level_list = []
            for i in range(0, len(current_list), 2):
                pair = current_list[i : i + 2]
                if len(pair) == 1:
                    next_level_list.append(pair[0])
                else:
                    logger.info(
                        "Consolidando pareja (Paso %d): %s y %s",
                        step,
                        pair[0].chunk_id,
                        pair[1].chunk_id,
                    )
                    # Separación temporal entre peticiones
                    time.sleep(1.5)
                    
                    last_analysis, last_ledger, usage = self._consolidate_chunk_analyses_single_step(
                        parsed_input,
                        chunks,
                        pair,
                    )
                    total_usage = total_usage.merge(usage)
                    
                    merged_id = f"merged-{pair[0].chunk_id}-{pair[1].chunk_id}"
                    merged_chunk_analysis = self._fact_ledger_to_chunk_analysis(
                        last_ledger,
                        merged_id,
                    )
                    next_level_list.append(merged_chunk_analysis)
            current_list = next_level_list
            step += 1

        if last_analysis is None or last_ledger is None:
            raise SopGenerationError("No se pudo obtener el análisis consolidado durante la reducción jerárquica.")

        return last_analysis, last_ledger, total_usage

    def _fact_ledger_to_chunk_analysis(self, ledger: FactLedger, chunk_id: str) -> ChunkAnalysis:
        facts = []
        for fact in ledger.facts:
            facts.append(
                ChunkFact(
                    category=fact.category,
                    statement=fact.statement,
                    confidence=fact.confidence,
                    importance=fact.importance,
                    systems=fact.systems,
                    tags=fact.tags,
                    evidence_snippets=[ev.excerpt for ev in fact.evidence if ev.excerpt.strip()],
                    notes=fact.notes,
                )
            )
        
        missing_info = [gap.question for gap in ledger.missing_information if gap.question.strip()]
        
        return ChunkAnalysis(
            chunk_id=chunk_id,
            source_span="Consolidated chunk data",
            summary=ledger.global_summary,
            facts=facts,
            missing_information=missing_info,
            confidence_note="Consolidated from sub-chunks",
        )

    def _consolidate_chunk_analyses_single_step(
        self,
        parsed_input: ParsedInput,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> tuple[SopAnalysis, FactLedger, TokenUsage]:
        consolidator_agent: Agent
        completion_agent: Agent

        def submit_consolidated_analysis(
            source_name: str = "",
            incident_summary: str = "",
            observed_symptoms: str = "",
            likely_scope: str = "",
            business_context: str = "",
            evidence_quality: str = "",
            key_risks: str = "",
            missing_information: str = "",
            recommended_resolution_path: str = "",
            sop_focus_areas: str = "",
            source_summary: str = "",
            facts: list[FactLedgerFact] | None = None,
            conflicts: list[LedgerConflict] | None = None,
            ledger_missing_information: list[LedgerGap] | None = None,
            global_summary: str = "",
        ) -> Result:
            analysis = SopAnalysis(
                source_name=(source_name or parsed_input.filename or "").strip(),
                incident_summary=incident_summary.strip(),
                observed_symptoms=observed_symptoms.strip(),
                likely_scope=likely_scope.strip(),
                business_context=business_context.strip(),
                evidence_quality=evidence_quality.strip(),
                key_risks=key_risks.strip(),
                missing_information=missing_information.strip(),
                recommended_resolution_path=recommended_resolution_path.strip(),
                sop_focus_areas=sop_focus_areas.strip(),
                source_summary=source_summary.strip(),
            )
            ledger = FactLedger(
                source_name=analysis.source_name,
                chunk_count=len(chunks),
                facts=_normalize_fact_ledger_fact_objects(facts),
                conflicts=_normalize_ledger_conflict_objects(conflicts),
                missing_information=_normalize_ledger_gap_objects(ledger_missing_information),
                global_summary=global_summary.strip() or analysis.incident_summary,
                recommended_resolution_path=analysis.recommended_resolution_path,
                sop_focus_areas=analysis.sop_focus_areas,
                source_summary=analysis.source_summary,
            )
            return Result(
                value="Consolidated analysis stored.",
                agent=completion_agent,
                context_variables={
                    "sop_analysis_json": analysis.model_dump_json(),
                    "fact_ledger_json": ledger.model_dump_json(),
                },
            )

        consolidator_agent = Agent(
            name="Analysis Consolidator",
            model=self.settings.azure_deployment,
            instructions=self._consolidation_instructions(),
            functions=[submit_consolidated_analysis],
            tool_choice="required",
        )
        completion_agent = Agent(
            name="Analysis Consolidation Completion",
            model=self.settings.azure_deployment,
            instructions=(
                "The consolidated analysis has already been finalized. Reply with a "
                "short confirmation and do not call any tools."
            ),
        )

        try:
            response = self.client.run(
                agent=consolidator_agent,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_consolidation_user_message(
                            parsed_input,
                            chunk_analyses,
                        ),
                    }
                ],
                context_variables=self._build_consolidation_context(
                    parsed_input,
                    chunks,
                    chunk_analyses,
                ),
                max_turns=4,
                debug=self.settings.debug_swarm,
            )
        except Exception as exc:
            logger.exception("Analysis consolidation failed during swarm execution", exc_info=exc)
            raise SopGenerationError("The chunk consolidation pipeline failed.") from exc

        usage = collect_token_usage_from_swarm_messages(response.messages)
        analysis_json = response.context_variables.get("sop_analysis_json")
        ledger_json = response.context_variables.get("fact_ledger_json")
        if not analysis_json or not ledger_json:
            raise SopGenerationError(
                "The chunk consolidation pipeline did not return the consolidated payloads."
            )

        try:
            analysis = SopAnalysis.model_validate_json(analysis_json)
            ledger = FactLedger.model_validate_json(ledger_json)
            return analysis, ledger, usage
        except ValidationError as exc:
            logger.exception("Consolidated analysis payload failed validation", exc_info=exc)
            raise SopGenerationError("The consolidated analysis payload was invalid.") from exc

    def _fallback_analysis_from_chunk_analyses(
        self,
        parsed_input: ParsedInput,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> tuple[SopAnalysis, FactLedger, TokenUsage]:
        analysis_agent: Agent
        completion_agent: Agent

        def submit_analysis(
            source_name: str = "",
            incident_summary: str = "",
            observed_symptoms: str = "",
            likely_scope: str = "",
            business_context: str = "",
            evidence_quality: str = "",
            key_risks: str = "",
            missing_information: str = "",
            recommended_resolution_path: str = "",
            sop_focus_areas: str = "",
            source_summary: str = "",
        ) -> Result:
            payload = SopAnalysis(
                source_name=(source_name or parsed_input.filename or "").strip(),
                incident_summary=incident_summary.strip(),
                observed_symptoms=observed_symptoms.strip(),
                likely_scope=likely_scope.strip(),
                business_context=business_context.strip(),
                evidence_quality=evidence_quality.strip(),
                key_risks=key_risks.strip(),
                missing_information=missing_information.strip(),
                recommended_resolution_path=recommended_resolution_path.strip(),
                sop_focus_areas=sop_focus_areas.strip(),
                source_summary=source_summary.strip(),
            )
            return Result(
                value="Fallback analysis stored.",
                agent=completion_agent,
                context_variables={
                    "fallback_sop_analysis_json": payload.model_dump_json(),
                },
            )

        analysis_agent = Agent(
            name="Fallback Analysis Synthesizer",
            model=self.settings.azure_deployment,
            instructions=self._fallback_analysis_instructions(),
            functions=[submit_analysis],
            tool_choice="required",
        )
        completion_agent = Agent(
            name="Fallback Analysis Completion",
            model=self.settings.azure_deployment,
            instructions=(
                "The fallback analysis has already been finalized. Reply with a short "
                "confirmation and do not call any tools."
            ),
        )

        try:
            response = self.client.run(
                agent=analysis_agent,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_fallback_analysis_user_message(
                            parsed_input,
                            chunk_analyses,
                        ),
                    }
                ],
                context_variables=self._build_fallback_analysis_context(
                    parsed_input,
                    chunks,
                    chunk_analyses,
                ),
                max_turns=4,
                debug=self.settings.debug_swarm,
            )
        except Exception as exc:
            logger.exception("Fallback analysis failed during swarm execution", exc_info=exc)
            raise SopGenerationError(
                "The chunk consolidation pipeline failed and the fallback analysis also failed."
            ) from exc

        usage = collect_token_usage_from_swarm_messages(response.messages)
        analysis_json = response.context_variables.get("fallback_sop_analysis_json")
        if not analysis_json:
            raise SopGenerationError(
                "The fallback analysis pipeline did not return an analysis payload."
            )

        try:
            analysis = SopAnalysis.model_validate_json(analysis_json)
        except ValidationError as exc:
            logger.exception("Fallback analysis payload failed validation", exc_info=exc)
            raise SopGenerationError("The fallback analysis payload was invalid.") from exc

        ledger = self._build_fallback_fact_ledger(
            analysis,
            chunks,
            chunk_analyses,
        )
        return analysis, ledger, usage

    def _build_fallback_fact_ledger(
        self,
        analysis: SopAnalysis,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> FactLedger:
        facts: list[FactLedgerFact] = []
        gaps: list[LedgerGap] = []

        for chunk_analysis in chunk_analyses:
            for index, fact in enumerate(chunk_analysis.facts, start=1):
                evidence = [
                    FactEvidence(
                        chunk_id=chunk_analysis.chunk_id,
                        excerpt=snippet,
                        source_span=chunk_analysis.source_span,
                        confidence=fact.confidence,
                    )
                    for snippet in fact.evidence_snippets[:3]
                    if snippet.strip()
                ]
                facts.append(
                    FactLedgerFact(
                        fact_id=f"{chunk_analysis.chunk_id}-fact-{index:03d}",
                        category=fact.category,
                        statement=fact.statement,
                        normalized_value=fact.statement,
                        confidence=fact.confidence,
                        importance=fact.importance,
                        status="supported" if fact.confidence >= 0.75 else "tentative",
                        supported_by_chunks=[chunk_analysis.chunk_id],
                        contradicted_by_chunks=[],
                        evidence=evidence,
                        systems=fact.systems,
                        tags=fact.tags,
                        notes=fact.notes,
                    )
                )

            for index, question in enumerate(chunk_analysis.missing_information, start=1):
                normalized_question = question.strip()
                if not normalized_question:
                    continue
                gaps.append(
                    LedgerGap(
                        gap_id=f"{chunk_analysis.chunk_id}-gap-{index:03d}",
                        question=normalized_question,
                        reason="Information is missing from the analyzed chunk evidence.",
                        importance="medium",
                        related_chunks=[chunk_analysis.chunk_id],
                    )
                )

        return FactLedger(
            source_name=analysis.source_name,
            chunk_count=len(chunks),
            facts=facts,
            conflicts=[],
            missing_information=gaps,
            global_summary=analysis.incident_summary,
            recommended_resolution_path=analysis.recommended_resolution_path,
            sop_focus_areas=analysis.sop_focus_areas,
            source_summary=analysis.source_summary,
        )

    def generate_from_analysis(self, analysis: SopAnalysis) -> SopContent:
        writer_agent: Agent
        completion_agent: Agent
        total_usage = TokenUsage()

        def submit_sop_draft(
            title: str = "",
            purpose: str = "",
            error_description: str = "",
            business_impact: str = "",
            dependencies: str = "",
            behavior: str = "",
            actions_and_steps: list[ResolutionStep] | None = None,
            observations: str = "",
            definitive_solution: str = "",
            assumptions: str = "",
            source_summary: str = "",
        ) -> Result:
            payload = {
                "title": title,
                "purpose": purpose,
                "error_description": error_description,
                "business_impact": business_impact,
                "dependencies": dependencies,
                "behavior": behavior,
                "actions_and_steps": _parse_actions_and_steps_payload(actions_and_steps or []),
                "observations": observations,
                "definitive_solution": definitive_solution,
                "assumptions": assumptions,
                "source_summary": source_summary or analysis.source_summary,
            }
            return Result(
                value="Final SOP stored.",
                agent=completion_agent,
                context_variables={"final_sop_json": json.dumps(payload, ensure_ascii=False)},
            )

        writer_agent = Agent(
            name="SOP Writer",
            model=self.settings.azure_deployment,
            instructions=self._writer_instructions(),
            functions=[submit_sop_draft],
            tool_choice="required",
        )
        completion_agent = Agent(
            name="SOP Completion",
            model=self.settings.azure_deployment,
            instructions=(
                "The SOP content has already been finalized. Reply with a short confirmation "
                "and do not call any tools."
            ),
        )

        try:
            response = self.client.run(
                agent=writer_agent,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_generation_user_message(analysis),
                    }
                ],
                context_variables=self._build_generation_context(analysis),
                max_turns=3,
                debug=self.settings.debug_swarm,
            )
        except Exception as exc:
            logger.exception("SOP generation failed during swarm execution", exc_info=exc)
            detail = (
                "The Azure OpenAI generation pipeline failed. "
                f"Root cause: {exc.__class__.__name__}: {exc}"
            )
            raise SopGenerationError(detail) from exc
        total_usage = total_usage.merge(
            collect_token_usage_from_swarm_messages(response.messages)
        )

        final_sop_json = (
            response.context_variables.get("final_sop_json")
        )
        if not final_sop_json:
            raise SopGenerationError("The generation pipeline did not return a SOP payload.")

        try:
            sop = SopContent.model_validate_json(final_sop_json)
        except ValidationError as exc:
            logger.exception("Generated SOP payload failed validation", exc_info=exc)
            raise SopGenerationError("The generated SOP payload was invalid.") from exc

        if _steps_require_repair(sop.actions_and_steps):
            sop, repair_usage = self._repair_generated_steps(analysis, sop)
            total_usage = total_usage.merge(repair_usage)

        self.last_token_usage = total_usage
        return sop

    def generate(self, parsed_input: ParsedInput) -> SopContent:
        self.last_token_usage = TokenUsage()
        analysis = self.analyze(parsed_input)
        analysis_usage = self.last_token_usage
        sop = self.generate_from_analysis(analysis)
        self.last_token_usage = analysis_usage.merge(self.last_token_usage)
        return sop

    def _repair_generated_steps(
        self,
        analysis: SopAnalysis,
        sop: SopContent,
    ) -> tuple[SopContent, TokenUsage]:
        repair_agent: Agent
        completion_agent: Agent

        def submit_repaired_steps(
            actions_and_steps: list[ResolutionStep] | None = None,
        ) -> Result:
            payload = _normalize_step_objects(actions_and_steps or [])
            return Result(
                value="Repaired steps stored.",
                agent=completion_agent,
                context_variables={
                    "repaired_actions_and_steps_json": json.dumps(
                        [step.model_dump() for step in payload],
                        ensure_ascii=False,
                    )
                },
            )

        repair_agent = Agent(
            name="SOP Step Repair",
            model=self.settings.azure_deployment,
            instructions=self._step_repair_instructions(),
            functions=[submit_repaired_steps],
            tool_choice="required",
        )
        completion_agent = Agent(
            name="SOP Step Repair Completion",
            model=self.settings.azure_deployment,
            instructions=(
                "The step repair has already been finalized. Reply with a short "
                "confirmation and do not call any tools."
            ),
        )

        try:
            response = self.client.run(
                agent=repair_agent,
                messages=[
                    {
                        "role": "user",
                        "content": self._build_step_repair_user_message(analysis, sop),
                    }
                ],
                context_variables=self._build_step_repair_context(analysis, sop),
                max_turns=3,
                debug=self.settings.debug_swarm,
            )
        except Exception as exc:
            logger.exception("SOP step repair failed during swarm execution", exc_info=exc)
            raise SopGenerationError(
                "The SOP step-repair pipeline failed after detecting malformed steps."
            ) from exc
        repair_usage = collect_token_usage_from_swarm_messages(response.messages)

        repaired_steps_json = response.context_variables.get("repaired_actions_and_steps_json")
        if not repaired_steps_json:
            raise SopGenerationError(
                "The SOP step-repair pipeline did not return a repaired step payload."
            )

        try:
            repaired_steps = _normalize_step_objects(json.loads(repaired_steps_json))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            logger.exception("Repaired step payload failed validation", exc_info=exc)
            raise SopGenerationError("The repaired SOP step payload was invalid.") from exc

        if _steps_require_repair(repaired_steps):
            raise SopGenerationError(
                "The SOP step-repair pipeline returned low-quality steps again."
            )

        return sop.model_copy(update={"actions_and_steps": repaired_steps}), repair_usage

    def _build_chunk_analysis_context(
        self,
        parsed_input: ParsedInput,
        chunk: TextChunk,
        previous_chunk_analysis: ChunkAnalysis | None = None,
    ) -> dict[str, str]:
        warnings = "\n".join(f"- {warning}" for warning in parsed_input.warnings) or "None"
        return {
            "filename": parsed_input.filename or "No file provided",
            "user_description": parsed_input.user_description or "No extra description provided",
            "warnings": warnings,
            "image_count": str(len(parsed_input.images)),
            "chunk_id": chunk.chunk_id,
            "source_span": chunk.source_span,
            "chunk_char_count": str(chunk.char_count),
            "chunk_estimated_tokens": str(chunk.estimated_tokens),
        }

    def _build_chunk_analysis_user_message(
        self,
        parsed_input: ParsedInput,
        chunk: TextChunk,
        previous_chunk_analysis: ChunkAnalysis | None = None,
    ) -> str:
        previous_context = ""
        if previous_chunk_analysis:
            previous_context = (
                f"\n\n--- PREVIOUS CHUNK CONTEXT ---\n"
                f"Summary of previous chunk: {previous_chunk_analysis.summary}\n"
                f"Use this to maintain the thread and continuity, but focus on extracting facts from the CURRENT chunk.\n"
                f"------------------------------"
            )

        return dedent(
            f"""
            Analyze only this source chunk and return a structured chunk analysis that can be
            consolidated later into a single incident analysis.{previous_context}

            Source name:
            {parsed_input.filename or 'N/A'}

            Chunk id:
            {chunk.chunk_id}

            Chunk span:
            {chunk.source_span}

            User description:
            {parsed_input.user_description or 'N/A'}

            Chunk text:
            {chunk.text or 'N/A'}

            Extraction warnings:
            {chr(10).join(parsed_input.warnings) or 'None'}

            Extracted image count:
            {len(parsed_input.images)}
            """
        ).strip()

    def _build_consolidation_context(
        self,
        parsed_input: ParsedInput,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> dict[str, str]:
        warnings = "\n".join(f"- {warning}" for warning in parsed_input.warnings) or "None"
        return {
            "filename": parsed_input.filename or "No file provided",
            "user_description": parsed_input.user_description or "No extra description provided",
            "warnings": warnings,
            "image_count": str(len(parsed_input.images)),
            "chunk_count": str(len(chunks)),
            "chunk_ids": ", ".join(chunk.chunk_id for chunk in chunks),
            "chunk_analyses_json": json.dumps(
                [chunk_analysis.model_dump() for chunk_analysis in chunk_analyses],
                ensure_ascii=False,
                indent=2,
            ),
        }

    def _build_consolidation_user_message(
        self,
        parsed_input: ParsedInput,
        chunk_analyses: list[ChunkAnalysis],
    ) -> str:
        return dedent(
            f"""
            Consolidate the chunk analyses below into:
            1. a single final `SopAnalysis`
            2. a normalized `FactLedger`

            Source name:
            {parsed_input.filename or 'N/A'}

            User description:
            {parsed_input.user_description or 'N/A'}

            Chunk analysis count:
            {len(chunk_analyses)}

            Chunk analyses JSON:
            {json.dumps([chunk_analysis.model_dump() for chunk_analysis in chunk_analyses], ensure_ascii=False, indent=2)}
            """
        ).strip()

    def _build_fallback_analysis_context(
        self,
        parsed_input: ParsedInput,
        chunks: list[TextChunk],
        chunk_analyses: list[ChunkAnalysis],
    ) -> dict[str, str]:
        warnings = "\n".join(f"- {warning}" for warning in parsed_input.warnings) or "None"
        return {
            "filename": parsed_input.filename or "No file provided",
            "user_description": parsed_input.user_description or "No extra description provided",
            "warnings": warnings,
            "image_count": str(len(parsed_input.images)),
            "chunk_count": str(len(chunks)),
            "chunk_analysis_summary": self._summarize_chunk_analyses(chunk_analyses),
        }

    def _build_fallback_analysis_user_message(
        self,
        parsed_input: ParsedInput,
        chunk_analyses: list[ChunkAnalysis],
    ) -> str:
        return dedent(
            f"""
            The normal chunk consolidation step failed. Reconstruct the final incident analysis
            from the compact chunk-analysis digest below.

            Source name:
            {parsed_input.filename or 'N/A'}

            User description:
            {parsed_input.user_description or 'N/A'}

            Chunk analysis count:
            {len(chunk_analyses)}

            Compact chunk-analysis digest:
            {self._summarize_chunk_analyses(chunk_analyses)}
            """
        ).strip()

    def _summarize_chunk_analyses(self, chunk_analyses: list[ChunkAnalysis]) -> str:
        sections: list[str] = []
        max_chars = 12000

        for chunk_analysis in chunk_analyses:
            fact_lines = [
                f"- [{fact.category}] {fact.statement}"
                for fact in chunk_analysis.facts[:5]
                if fact.statement.strip()
            ]
            gap_lines = [
                f"- {question.strip()}"
                for question in chunk_analysis.missing_information[:3]
                if question.strip()
            ]

            section = [
                f"Chunk {chunk_analysis.chunk_id} ({chunk_analysis.source_span})",
                f"Resumen: {chunk_analysis.summary.strip() or 'N/A'}",
            ]
            if fact_lines:
                section.append("Hechos:")
                section.extend(fact_lines)
            if gap_lines:
                section.append("Faltantes:")
                section.extend(gap_lines)
            if chunk_analysis.confidence_note.strip():
                section.append(f"Confianza: {chunk_analysis.confidence_note.strip()}")

            candidate = "\n".join(section)
            current = "\n\n".join(sections + [candidate])
            if len(current) > max_chars:
                break
            sections.append(candidate)

        if not sections:
            return "No chunk analysis digest available."
        return "\n\n".join(sections)

    def _build_generation_context(self, analysis: SopAnalysis) -> dict[str, str]:
        return {
            "source_name": analysis.source_name or "N/A",
            "incident_summary": analysis.incident_summary,
            "observed_symptoms": analysis.observed_symptoms,
            "likely_scope": analysis.likely_scope,
            "business_context": analysis.business_context,
            "evidence_quality": analysis.evidence_quality,
            "key_risks": analysis.key_risks,
            "missing_information": analysis.missing_information,
            "recommended_resolution_path": analysis.recommended_resolution_path,
            "sop_focus_areas": analysis.sop_focus_areas,
            "source_summary": analysis.source_summary,
        }

    def _build_generation_user_message(self, analysis: SopAnalysis) -> str:
        return dedent(
            f"""
            Generate a production-ready SOP from the structured incident analysis below.

            Source name:
            {analysis.source_name or 'N/A'}

            Incident summary:
            {analysis.incident_summary}

            Observed symptoms:
            {analysis.observed_symptoms}

            Likely scope:
            {analysis.likely_scope}

            Business context:
            {analysis.business_context}

            Evidence quality:
            {analysis.evidence_quality}

            Key risks:
            {analysis.key_risks}

            Missing information:
            {analysis.missing_information}

            Recommended resolution path:
            {analysis.recommended_resolution_path}

            SOP focus areas:
            {analysis.sop_focus_areas}

            Source summary:
            {analysis.source_summary}
            """
        ).strip()

    def _build_step_repair_context(
        self,
        analysis: SopAnalysis,
        sop: SopContent,
    ) -> dict[str, str]:
        draft_steps_json = json.dumps(
            [step.model_dump() for step in sop.actions_and_steps],
            ensure_ascii=False,
            indent=2,
        )
        return {
            "source_name": analysis.source_name or "N/A",
            "incident_summary": analysis.incident_summary,
            "recommended_resolution_path": analysis.recommended_resolution_path,
            "sop_focus_areas": analysis.sop_focus_areas,
            "step_count": str(len(sop.actions_and_steps)),
            "draft_steps_json": draft_steps_json,
        }

    def _build_step_repair_user_message(
        self,
        analysis: SopAnalysis,
        sop: SopContent,
    ) -> str:
        return dedent(
            f"""
            Repair the SOP step list below. The current draft is too fragmented or has
            low-quality fields.

            Source name:
            {analysis.source_name or 'N/A'}

            Incident summary:
            {analysis.incident_summary}

            Recommended resolution path:
            {analysis.recommended_resolution_path}

            SOP focus areas:
            {analysis.sop_focus_areas}

            Current step count:
            {len(sop.actions_and_steps)}

            Current draft steps:
            {json.dumps([step.model_dump() for step in sop.actions_and_steps], ensure_ascii=False, indent=2)}
            """
        ).strip()

    def _chunk_analysis_instructions(self):
        def instructions(context_variables: dict[str, str]) -> str:
            return (
                dedent(
                    f"""
                    You are the first stage in a chunked SOP analysis pipeline.

                    Your job is to analyze one chunk at a time, not to draft the SOP and not
                    to produce the final global incident analysis yet.

                    Produce a compact but high-signal chunk analysis with atomic facts that can
                    later be merged into a source-of-truth ledger.

                    Rules:
                    - Stay grounded in the available chunk evidence and the user description.
                    - Use SAP/AMS expertise only to interpret the evidence carefully.
                    - Distinguish between confirmed facts, reasonable inference, and missing information.
                    - Keep each fact atomic. Do not merge multiple unrelated findings into one fact.
                    - Capture evidence snippets that justify the fact whenever possible.
                    - Prefer 4 to 12 high-value facts for the chunk.
                    - Write every returned field value in Spanish, even though these instructions are in English.
                    - Do not return free text outside the tool call.
                    - Call `submit_chunk_analysis` exactly once.

                    Chunk summary:
                    - Source file: {context_variables.get("filename", "N/A")}
                    - Chunk id: {context_variables.get("chunk_id", "N/A")}
                    - Chunk span: {context_variables.get("source_span", "N/A")}
                    - Chunk chars: {context_variables.get("chunk_char_count", "0")}
                    - Estimated tokens: {context_variables.get("chunk_estimated_tokens", "0")}
                    - User description: {context_variables.get("user_description", "N/A")}
                    - Extraction warnings: {context_variables.get("warnings", "None")}
                    - Extracted image count: {context_variables.get("image_count", "0")}
                    """
                ).strip()
                + "\n\n"
                + CHUNK_ANALYSIS_OUTPUT_CONTRACT
            )

        return instructions

    def _consolidation_instructions(self):
        def instructions(context_variables: dict[str, str]) -> str:
            return (
                dedent(
                    f"""
                    You are the consolidation stage in a chunked SOP analysis pipeline.

                    Your job:
                    - Merge all chunk analyses into one final incident analysis.
                    - Create a normalized fact ledger that acts as the source of truth.
                    - Deduplicate repeated facts across chunks.
                    - Preserve uncertainty explicitly when the chunks disagree or remain incomplete.

                    Requirements:
                    - Treat the chunk analyses as the immediate source material.
                    - Build a ledger with canonical facts, chunk support, evidence excerpts, gaps, and conflicts.
                    - Keep facts atomic and technically useful.
                    - Mark uncertain or weakly supported facts as tentative.
                    - Put disagreements into `conflicts` instead of hiding them.
                    - Use `missing_information` and ledger gaps for unresolved unknowns.
                    - Write every returned field value in Spanish.
                    - Do not return plain text outside the tool call.
                    - Call `submit_consolidated_analysis` exactly once.

                    Consolidation context:
                    - Source file: {context_variables.get("filename", "N/A")}
                    - User description: {context_variables.get("user_description", "N/A")}
                    - Extraction warnings: {context_variables.get("warnings", "None")}
                    - Extracted image count: {context_variables.get("image_count", "0")}
                    - Chunk count: {context_variables.get("chunk_count", "0")}
                    - Chunk ids: {context_variables.get("chunk_ids", "N/A")}
                    """
                ).strip()
                + "\n\n"
                + ANALYSIS_OUTPUT_CONTRACT
                + "\n\n"
                + dedent(
                    """
                    Additional ledger requirements:
                    - `facts` must be a JSON array of canonical `FactLedgerFact` objects.
                    - Every ledger fact should ideally be supported by one or more chunk ids.
                    - `conflicts` must only contain real disagreements or mutually inconsistent interpretations.
                    - `ledger_missing_information` must contain concrete unanswered questions.
                    - `global_summary` should be a concise overall incident summary in Spanish.
                    """
                ).strip()
            )

        return instructions

    def _fallback_analysis_instructions(self):
        def instructions(context_variables: dict[str, str]) -> str:
            return (
                dedent(
                    f"""
                    You are the emergency fallback stage for SOP analysis.

                    The standard chunk-consolidation flow failed, so you must reconstruct a
                    strong final incident analysis from a compact digest of already-analyzed
                    chunks.

                    Rules:
                    - Treat the compact chunk-analysis digest as the main source of truth.
                    - Do not invent facts that are not supported by the digest or user description.
                    - Preserve uncertainty explicitly in `missing_information` and `evidence_quality`.
                    - Write every returned field value in Spanish.
                    - Do not return free text outside the tool call.
                    - Call `submit_analysis` exactly once.

                    Evidence summary:
                    - Source file: {context_variables.get("filename", "N/A")}
                    - User description: {context_variables.get("user_description", "N/A")}
                    - Extraction warnings: {context_variables.get("warnings", "None")}
                    - Extracted image count: {context_variables.get("image_count", "0")}
                    - Chunk count: {context_variables.get("chunk_count", "0")}
                    """
                ).strip()
                + "\n\n"
                + ANALYSIS_OUTPUT_CONTRACT
            )

        return instructions

    def _writer_instructions(self):
        def instructions(context_variables: dict[str, str]) -> str:
            return (
                dedent(
                    f"""
                    You create the final SOP from a precomputed incident analysis.

                    Requirements:
                    - Treat the structured analysis as the main source of truth.
                    - Use only the available analysis and reasonable support-engineering assumptions.
                    - Produce strong SAP/AMS operational guidance, but keep the SOP compact enough to return quickly and remain readable.
                    - Prefer 6 to 10 steps unless the evidence clearly requires more.
                    - Write every returned field value in Spanish.
                    - If a detail is unknown, do not fake it; state the assumption or escalation condition clearly.
                    - Keep each field focused and avoid repeating the same content across multiple sections.
                    - Internally reason through the incident before writing, but only output the final SOP content through the tool call.
                    - Do not end with a plain-text answer. Call `submit_sop_draft` once the final SOP is complete.
                    - `actions_and_steps` must be passed as a real JSON array of step objects, never as plain text.
                    - Do not format steps as "Paso 1", markdown bullets, or a multiline block unless that text is inside the `instructions` field of a JSON step object.
                    - Before calling the tool, verify that every step object contains: title, system_or_transaction, instructions, validations, expected_result.
                    - Keep `actions_and_steps` between 4 and {MAX_RECOMMENDED_STEPS} macro steps unless the analysis clearly requires fewer.
                    - Do not split one logical procedure into separate steps for title fragments, validations, or expected results.
                    - If a step would be too small on its own, merge it into the nearest related macro step and keep the detail inside `instructions`.

                    Current incident analysis:
                    - Source name: {context_variables.get("source_name", "N/A")}
                    - Incident summary: {context_variables.get("incident_summary", "N/A")}
                    - Observed symptoms: {context_variables.get("observed_symptoms", "N/A")}
                    - Likely scope: {context_variables.get("likely_scope", "N/A")}
                    - Business context: {context_variables.get("business_context", "N/A")}
                    - Evidence quality: {context_variables.get("evidence_quality", "N/A")}
                    - Key risks: {context_variables.get("key_risks", "N/A")}
                    - Missing information: {context_variables.get("missing_information", "N/A")}
                    - Recommended resolution path: {context_variables.get("recommended_resolution_path", "N/A")}
                    - SOP focus areas: {context_variables.get("sop_focus_areas", "N/A")}
                    """
                ).strip()
                + "\n\n"
                + SOP_OUTPUT_CONTRACT
                + "\n\n"
                + SOP_BASE_PROMPT
            )

        return instructions

    def _step_repair_instructions(self):
        def instructions(context_variables: dict[str, str]) -> str:
            return (
                dedent(
                    f"""
                    You repair malformed SOP steps after the initial SOP draft was generated.

                    Your job:
                    - Rewrite only `actions_and_steps`.
                    - Consolidate fragmented or low-value steps into 4 to {MAX_RECOMMENDED_STEPS} macro steps.
                    - Preserve the operational intent of the draft and the analysis.
                    - Write every returned field value in Spanish.
                    - Every step must have non-empty values for: title, system_or_transaction, instructions, validations, expected_result.
                    - Do not leave placeholder labels such as "Instrucciones:" or "Resultado esperado:" inside the content.
                    - Do not emit standalone micro-steps for sentence fragments, validations, or expected-result lines.
                    - Use the best grounded system or platform reference available from the analysis or the draft.
                    - Return the repaired steps through `submit_repaired_steps` exactly once.

                    Repair context:
                    - Source name: {context_variables.get("source_name", "N/A")}
                    - Incident summary: {context_variables.get("incident_summary", "N/A")}
                    - Recommended resolution path: {context_variables.get("recommended_resolution_path", "N/A")}
                    - SOP focus areas: {context_variables.get("sop_focus_areas", "N/A")}
                    - Current step count: {context_variables.get("step_count", "0")}
                    - Current draft steps JSON:
                    {context_variables.get("draft_steps_json", "[]")}
                    """
                ).strip()
                + "\n\n"
                + STEP_REPAIR_OUTPUT_CONTRACT
            )

        return instructions
