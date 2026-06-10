from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import fitz
from docx import Document
from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings
from app.schemas.sop import InputImage, ParsedInput

logger = logging.getLogger(__name__)

TRANSCRIPT_MARKERS = (
    "transcript",
    "speaker view",
    "meeting transcript",
    "joined the meeting",
    "left the meeting",
    "started transcription",
    "stopped transcription",
)
TIMESTAMP_LINE_PATTERN = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\s*$", re.IGNORECASE)
SPEAKER_LINE_PATTERN = re.compile(
    r"^\s*[A-Z][A-Za-z0-9 .,'_-]{1,80}\s*:\s+\S+"
)
SMALL_IMAGE_MAX_DIMENSION = 160
SQUARE_IMAGE_RATIO_MIN = 0.85
SQUARE_IMAGE_RATIO_MAX = 1.15
REPEATED_IMAGE_THRESHOLD = 3


class DocumentParser:
    supported_extensions = {".pdf", ".docx", ".doc"}

    def __init__(self, settings: Settings):
        self.settings = settings

    async def parse(
        self,
        upload: UploadFile | None,
        description: str | None,
        *,
        is_transcript: bool = False,
    ) -> ParsedInput:
        normalized_description = (description or "").strip() or None

        if upload is None and not normalized_description:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Either a file or a description must be provided.",
            )

        if upload is None:
            return ParsedInput(user_description=normalized_description)

        suffix = Path(upload.filename or "input").suffix.lower()
        if suffix not in self.supported_extensions:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported file type. Allowed extensions: .pdf, .docx, .doc",
            )

        payload = await upload.read()
        if not payload:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty.",
            )
        if len(payload) > self.settings.max_upload_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"The uploaded file exceeds the {self.settings.max_upload_size_mb} MB "
                    "limit."
                ),
            )
        if suffix == ".doc" and not self.settings.allow_legacy_doc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    "Legacy .doc uploads are disabled. Convert the file to .docx or set "
                    "ALLOW_LEGACY_DOC=true."
                ),
            )

        try:
            if suffix == ".pdf":
                parsed = self._parse_pdf(payload, is_transcript=is_transcript)
            elif suffix == ".docx":
                parsed = self._parse_docx(payload, is_transcript=is_transcript)
            else:
                parsed = self._parse_doc(payload, is_transcript=is_transcript)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed to parse uploaded document %s", upload.filename, exc_info=exc)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The uploaded file could not be parsed.",
            ) from exc

        parsed.filename = upload.filename
        parsed.media_type = upload.content_type
        parsed.user_description = normalized_description
        return parsed

    def _parse_pdf(self, payload: bytes, *, is_transcript: bool = False) -> ParsedInput:
        text_chunks: list[str] = []
        images: list[InputImage] = []
        warnings: list[str] = []

        with fitz.open(stream=payload, filetype="pdf") as document:
            for page_index in range(document.page_count):
                page = document.load_page(page_index)
                page_text = page.get_text("text").strip()
                if page_text:
                    text_chunks.append(f"[Page {page_index + 1}]\n{page_text}")

                for image_index, image_meta in enumerate(page.get_images(full=True), start=1):
                    xref = image_meta[0]
                    try:
                        extracted = document.extract_image(xref)
                    except Exception as exc:
                        logger.warning(
                            "Skipping unreadable PDF image xref=%s on page %s",
                            xref,
                            page_index + 1,
                            exc_info=exc,
                        )
                        warnings.append(f"Skipped an unreadable image on page {page_index + 1}.")
                        continue
                    images.append(
                        self._build_input_image(
                            filename=(
                                f"page-{page_index + 1}-image-{image_index}."
                                f"{extracted.get('ext', 'png')}"
                            ),
                            content_type=f"image/{extracted.get('ext', 'png')}",
                            data=extracted["image"],
                        )
                    )

        if not text_chunks:
            warnings.append("No readable text was extracted from the PDF.")

        extracted_text = "\n\n".join(text_chunks).strip()
        images = self._finalize_images(
            images,
            extracted_text,
            warnings,
            is_transcript=is_transcript,
        )

        return ParsedInput(
            extracted_text=extracted_text,
            images=images,
            warnings=warnings,
        )

    def _parse_docx(self, payload: bytes, *, is_transcript: bool = False) -> ParsedInput:
        document = Document(BytesIO(payload))
        text_chunks: list[str] = []

        for paragraph in document.paragraphs:
            value = paragraph.text.strip()
            if value:
                text_chunks.append(value)

        for table in document.tables:
            for row in table.rows:
                values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if values:
                    text_chunks.append(" | ".join(values))

        extracted_text = "\n".join(text_chunks).strip()
        warnings: list[str] = []
        images = self._extract_docx_images(payload)
        images = self._finalize_images(
            images,
            extracted_text,
            warnings,
            is_transcript=is_transcript,
        )
        if not text_chunks:
            warnings.append("No readable text was extracted from the DOCX file.")

        return ParsedInput(
            extracted_text=extracted_text,
            images=images,
            warnings=warnings,
        )

    def _parse_doc(self, payload: bytes, *, is_transcript: bool = False) -> ParsedInput:
        soffice = shutil.which("soffice")
        if not soffice:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "Legacy .doc files require LibreOffice (`soffice`) in PATH for "
                    "headless conversion, or upload the document as .docx instead."
                ),
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "source.doc"
            input_path.write_bytes(payload)

            command = [
                soffice,
                "--headless",
                "--convert-to",
                "docx",
                "--outdir",
                str(temp_path),
                str(input_path),
            ]
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=(settings.legacy_doc_conversion_timeout_seconds or None),
                )
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="LibreOffice timed out while converting the .doc file.",
                ) from exc
            output_path = temp_path / "source.docx"
            if completed.returncode != 0 or not output_path.exists():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="LibreOffice could not convert the .doc file to .docx.",
                )
            return self._parse_docx(
                output_path.read_bytes(),
                is_transcript=is_transcript,
            )

    def _finalize_images(
        self,
        images: list[InputImage],
        extracted_text: str,
        warnings: list[str],
        *,
        is_transcript: bool,
    ) -> list[InputImage]:
        if is_transcript:
            excluded_images = [
                image.model_copy(
                    update={
                        "include_in_output": False,
                        "exclusion_reason": "explicit_transcript",
                    }
                )
                for image in images
            ]
            if excluded_images:
                warnings.append(
                    "Ignored document images because the input was marked as a transcript."
                )
            return excluded_images

        return self._apply_transcript_image_filter(images, extracted_text, warnings)

    def _extract_docx_images(self, payload: bytes) -> list[InputImage]:
        images: list[InputImage] = []
        try:
            with ZipFile(BytesIO(payload)) as archive:
                for member in archive.namelist():
                    if not member.startswith("word/media/"):
                        continue
                    suffix = Path(member).suffix.lower().lstrip(".") or "png"
                    images.append(
                        self._build_input_image(
                            filename=Path(member).name,
                            content_type=f"image/{suffix}",
                            data=archive.read(member),
                        )
                    )
        except BadZipFile as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The uploaded DOCX file is invalid or corrupted.",
            ) from exc
        return images

    def _build_input_image(
        self,
        *,
        filename: str,
        content_type: str,
        data: bytes,
    ) -> InputImage:
        import base64
        width, height = self._read_image_dimensions(data)
        b64_data = base64.b64encode(data).decode("ascii")
        return InputImage(
            filename=filename,
            content_type=content_type,
            data=b64_data,
            width=width,
            height=height,
            sha256=hashlib.sha256(data).hexdigest(),
        )

    def _read_image_dimensions(self, data: bytes) -> tuple[int, int]:
        try:
            profile = fitz.image_profile(data)
        except Exception as exc:
            logger.warning("Could not read extracted image dimensions.", exc_info=exc)
            return 0, 0

        width = int(profile.get("width") or 0)
        height = int(profile.get("height") or 0)
        return width, height

    def _apply_transcript_image_filter(
        self,
        images: list[InputImage],
        extracted_text: str,
        warnings: list[str],
    ) -> list[InputImage]:
        if not images or not self._looks_like_transcript_text(extracted_text):
            return images

        duplicate_counts = Counter(
            image.sha256 for image in images if image.sha256
        )
        filtered_count = 0
        filtered_images: list[InputImage] = []

        for image in images:
            duplicate_count = duplicate_counts.get(image.sha256, 1)
            if self._is_repeated_square_thumbnail(image, duplicate_count):
                filtered_images.append(
                    image.model_copy(
                        update={
                            "include_in_output": False,
                            "exclusion_reason": "repeated_transcript_thumbnail",
                        }
                    )
                )
                filtered_count += 1
                continue

            filtered_images.append(image)

        if filtered_count:
            warnings.append(
                "Filtered repeated thumbnail images from the transcript evidence section."
            )

        return filtered_images

    def _looks_like_transcript_text(self, text: str) -> bool:
        normalized = text.lower()
        marker_hits = sum(1 for marker in TRANSCRIPT_MARKERS if marker in normalized)
        timestamp_lines = 0
        speaker_lines = 0

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if TIMESTAMP_LINE_PATTERN.match(line):
                timestamp_lines += 1
            if SPEAKER_LINE_PATTERN.match(line):
                speaker_lines += 1

        return marker_hits >= 1 or timestamp_lines >= 3 or speaker_lines >= 3

    def _is_repeated_square_thumbnail(
        self,
        image: InputImage,
        duplicate_count: int,
    ) -> bool:
        if image.width <= 0 or image.height <= 0:
            return False

        max_dimension = max(image.width, image.height)
        if max_dimension > SMALL_IMAGE_MAX_DIMENSION:
            return False

        aspect_ratio = image.width / image.height
        if not (SQUARE_IMAGE_RATIO_MIN <= aspect_ratio <= SQUARE_IMAGE_RATIO_MAX):
            return False

        return duplicate_count >= REPEATED_IMAGE_THRESHOLD
