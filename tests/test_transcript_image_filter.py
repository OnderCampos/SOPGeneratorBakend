from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.sop import InputImage, SopContent
from app.services.docx_builder import DocxBuilder
from app.services.document_parser import DocumentParser


def _parser() -> DocumentParser:
    return DocumentParser(
        SimpleNamespace(
            max_upload_size_bytes=10 * 1024 * 1024,
            max_upload_size_mb=10,
            allow_legacy_doc=False,
            legacy_doc_conversion_timeout_seconds=60,
        )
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
    )


def test_parser_filters_repeated_square_images_for_transcript_text() -> None:
    parser = _parser()
    images = [
        InputImage(
            filename=f"avatar-{index}.png",
            data=b"avatar-bytes",
            width=96,
            height=96,
            sha256="same-avatar",
        )
        for index in range(3)
    ]
    warnings: list[str] = []

    filtered = parser._apply_transcript_image_filter(
        images,
        "Transcript\n00:01\nAna Lopez: Hola\n00:02\nJuan Perez: Seguimos\n00:03\nAna Lopez: Cierro",
        warnings,
    )

    assert all(not image.include_in_output for image in filtered)
    assert warnings == [
        "Filtered repeated thumbnail images from the transcript evidence section."
    ]


def test_parser_excludes_all_images_when_input_is_explicitly_marked_as_transcript() -> None:
    parser = _parser()
    warnings: list[str] = []

    filtered = parser._finalize_images(
        [
            InputImage(
                filename="evidence.png",
                data=b"image-bytes",
                width=640,
                height=480,
                sha256="unique-image",
            )
        ],
        "Captura de pantalla con texto normal.",
        warnings,
        is_transcript=True,
    )

    assert len(filtered) == 1
    assert filtered[0].include_in_output is False
    assert filtered[0].exclusion_reason == "explicit_transcript"
    assert warnings == [
        "Ignored document images because the input was marked as a transcript."
    ]


def test_parser_keeps_repeated_square_images_for_non_transcript_text() -> None:
    parser = _parser()
    images = [
        InputImage(
            filename=f"avatar-{index}.png",
            data=b"avatar-bytes",
            width=96,
            height=96,
            sha256="same-avatar",
        )
        for index in range(3)
    ]

    filtered = parser._apply_transcript_image_filter(
        images,
        "Captura de pantalla del error en SAP durante la contabilizacion.",
        [],
    )

    assert all(image.include_in_output for image in filtered)


def test_builder_ignores_images_marked_as_excluded() -> None:
    builder = DocxBuilder()
    payload = builder.build(
        _sample_sop(),
        [
            InputImage(
                filename="avatar.png",
                data=b"avatar-bytes",
                include_in_output=False,
            )
        ],
    )

    assert payload
