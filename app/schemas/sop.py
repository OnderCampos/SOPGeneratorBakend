from typing import Literal

from pydantic import BaseModel, Field


class SopAnalysis(BaseModel):
    source_name: str = ""
    incident_summary: str = Field(
        ..., description="Short incident-level summary of the analyzed input."
    )
    observed_symptoms: str = Field(
        ..., description="Concrete symptoms, triggers, and observed failure behavior."
    )
    likely_scope: str = Field(
        ..., description="Affected process, system scope, and likely impacted areas."
    )
    business_context: str = Field(
        ..., description="Operational context and why the issue matters to the business."
    )
    evidence_quality: str = Field(
        ..., description="Assessment of the evidence quality and notable extraction limits."
    )
    key_risks: str = Field(
        ..., description="Main operational, data, or process risks inferred from the input."
    )
    missing_information: str = Field(
        ..., description="Important unknowns that should be validated during resolution."
    )
    recommended_resolution_path: str = Field(
        ..., description="Best-supported remediation direction based on the evidence."
    )
    sop_focus_areas: str = Field(
        ..., description="Areas the SOP must cover with the highest level of precision."
    )
    source_summary: str = Field(
        ..., description="Compact summary of the source evidence used in the analysis."
    )


class TokenUsagePayload(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0


class ParseSopResponse(BaseModel):
    parsed_input: "ParsedInput"
    chunks: list["TextChunk"]


class AnalyzeChunkRequest(BaseModel):
    parsed_input: "ParsedInput"
    chunk: "TextChunk"
    previous_analysis: "ChunkAnalysis | None" = None


class AnalyzeChunkResponse(BaseModel):
    analysis: "ChunkAnalysis"
    token_usage: TokenUsagePayload


class ConsolidateRequest(BaseModel):
    parsed_input: "ParsedInput"
    chunks: list["TextChunk"]
    chunk_analyses: list["ChunkAnalysis"]


class ConsolidateResponse(BaseModel):
    analysis: "SopAnalysis"
    ledger: "FactLedger"
    token_usage: TokenUsagePayload


class TaskSubmissionResponse(BaseModel):
    task_id: str
    status: Literal["processing", "completed", "error"]


class TaskStatusResponse(BaseModel):
    task_id: str
    status: Literal["processing", "completed", "error"]
    result: ConsolidateResponse | None = None
    detail: str | None = None


class AnalyzeSopResponse(BaseModel):
    analysis: SopAnalysis
    token_usage: TokenUsagePayload


class ResolutionStep(BaseModel):
    title: str = Field(..., description="Short imperative title for the step.")
    system_or_transaction: str = Field(
        ..., description="SAP system, module, transaction, or platform involved. Must be specific."
    )
    instructions: str = Field(
        ..., description="Detailed technical execution instructions. Use real transactions, paths, or commands. Avoid academic descriptions."
    )
    validations: str = Field(
        ..., description="Critical validations, explicit checks or controls that confirm the step is correct."
    )
    expected_result: str = Field(
        ..., description="Expected outcome after the step is completed."
    )
    exceptions: str = Field(
        ..., description="Common errors, exceptions, or failures during this step and how to handle them."
    )
    decisions: str = Field(
        ..., description="Conditional logic: IF X happens THEN do Y. Escalation paths."
    )


class SopContent(BaseModel):
    title: str
    purpose: str
    error_description: str
    business_impact: str
    dependencies: str
    behavior: str
    actions_and_steps: list[ResolutionStep]
    observations: str
    definitive_solution: str
    assumptions: str = ""
    source_summary: str = ""


class GeneratedDocumentResponse(BaseModel):
    filename: str
    media_type: str
    content_base64: str
    token_usage: TokenUsagePayload
    analysis: SopAnalysis | None = None


class InputImage(BaseModel):
    filename: str
    content_type: str = "image/png"
    data: str
    width: int = 0
    height: int = 0
    sha256: str = ""
    include_in_output: bool = True
    exclusion_reason: str = ""


class ParsedInput(BaseModel):
    filename: str | None = None
    media_type: str | None = None
    user_description: str | None = None
    extracted_text: str = ""
    images: list[InputImage] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


FactCategory = Literal[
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
]
FactImportance = Literal["low", "medium", "high"]
FactStatus = Literal["supported", "tentative", "conflicted"]


class TextChunk(BaseModel):
    chunk_id: str
    sequence: int
    text: str
    source_span: str
    char_count: int = 0
    estimated_tokens: int = 0


class FactEvidence(BaseModel):
    chunk_id: str
    excerpt: str
    source_span: str = ""
    confidence: float = Field(default=0.0, ge=0, le=1)


class ChunkFact(BaseModel):
    category: FactCategory
    statement: str
    confidence: float = Field(default=0.0, ge=0, le=1)
    importance: FactImportance = "medium"
    systems: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    notes: str = ""


class ChunkAnalysis(BaseModel):
    chunk_id: str
    source_span: str
    summary: str
    facts: list[ChunkFact] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence_note: str = ""


class FactLedgerFact(BaseModel):
    fact_id: str
    category: FactCategory
    statement: str
    normalized_value: str = ""
    confidence: float = Field(default=0.0, ge=0, le=1)
    importance: FactImportance = "medium"
    status: FactStatus = "supported"
    supported_by_chunks: list[str] = Field(default_factory=list)
    contradicted_by_chunks: list[str] = Field(default_factory=list)
    evidence: list[FactEvidence] = Field(default_factory=list)
    systems: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class LedgerConflict(BaseModel):
    conflict_id: str
    topic: str
    description: str
    related_fact_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    severity: FactImportance = "medium"
    resolution_guidance: str = ""


class LedgerGap(BaseModel):
    gap_id: str
    question: str
    reason: str
    importance: FactImportance = "medium"
    related_chunks: list[str] = Field(default_factory=list)


class FactLedger(BaseModel):
    source_name: str = ""
    chunk_count: int = 0
    facts: list[FactLedgerFact] = Field(default_factory=list)
    conflicts: list[LedgerConflict] = Field(default_factory=list)
    missing_information: list[LedgerGap] = Field(default_factory=list)
    global_summary: str = ""
    recommended_resolution_path: str = ""
    sop_focus_areas: str = ""
    source_summary: str = ""
