from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.sop import SopContent
from app.services.docx_builder import DocxBuilder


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
    )


def test_generated_document_includes_contents_page_before_body() -> None:
    payload = DocxBuilder().build(_sample_sop(), [])
    document = Document(BytesIO(payload))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]

    assert len(document.sections) == 3

    contents_index = paragraphs.index("Contenido")
    body_title_index = paragraphs.index("ERRORES CONOCIDOS")

    assert contents_index < body_title_index
    assert any(
        "Propósito del Documento" in paragraph
        for paragraph in paragraphs[contents_index + 1 : body_title_index]
    )

    with ZipFile(BytesIO(payload)) as archive:
        document_xml = archive.read("word/document.xml").decode("utf-8")
        settings_xml = archive.read("word/settings.xml").decode("utf-8")

    assert "PAGEREF SopTocPurpose \\h" in document_xml
    assert 'w:updateFields w:val="true"' in settings_xml
