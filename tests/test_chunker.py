from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.sop import ParsedInput
from app.services.chunker import Chunker


def test_chunker_splits_long_text_into_multiple_chunks() -> None:
    text = "\n\n".join(
        [
            "Bloque uno con detalles del incidente en SAP FI y comportamiento observado.",
            "Bloque dos con evidencia adicional del error y validaciones iniciales.",
            "Bloque tres con riesgos operativos y notas de negocio relevantes.",
            "Bloque cuatro con datos de seguimiento y restricciones del proceso.",
        ]
    )
    chunker = Chunker(max_chars=120, overlap_chars=20)

    chunks = chunker.chunk_text(text)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "chunk-001"
    assert all(chunk.char_count <= 120 for chunk in chunks)
    assert all(chunk.source_span.startswith("chars ") for chunk in chunks)


def test_chunker_uses_description_when_extracted_text_is_missing() -> None:
    chunker = Chunker(max_chars=200, overlap_chars=0)

    chunks = chunker.chunk_parsed_input(
        ParsedInput(
            user_description="Error en MIRO al contabilizar factura con bloqueo de datos maestros.",
            extracted_text="",
        )
    )

    assert len(chunks) == 1
    assert "MIRO" in chunks[0].text
