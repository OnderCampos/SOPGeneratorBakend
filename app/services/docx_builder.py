from __future__ import annotations

import logging
import re
import unicodedata
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.document import Document as DocumentObject
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from docx.table import _Cell
from docx.text.paragraph import Paragraph

from app.schemas.sop import InputImage, ResolutionStep, SopContent

logger = logging.getLogger(__name__)


SECTION_ALIASES = {
    "purpose": [
        "purpose",
        "purpose of the document",
        "proposito",
        "objetivo",
        "proposito del documento",
    ],
    "error_description": [
        "error description",
        "descripcion del error",
        "describir el error encontrado",
    ],
    "business_impact": [
        "business impact",
        "impacto al negocio",
        "impacto en el negocio",
    ],
    "dependencies": ["dependencies", "dependencias"],
    "operation_errors": [
        "errores presentados durante la operacion",
        "errors presented during operation",
    ],
    "behavior": ["behavior", "comportamiento"],
    "actions_and_steps": [
        "actions and steps",
        "acciones y pasos a seguir",
        "steps to follow",
    ],
    "observations": ["observations", "observaciones", "notes"],
    "definitive_solution": ["definitive solution", "solucion definitiva"],
    "evidence": ["evidence", "screenshots", "anexos", "supporting images"],
}

SECTION_TITLES = {
    "purpose": "1. Prop\u00f3sito del Documento",
    "error_overview": "2. Descripci\u00f3n del Error",
    "error_description": "2.1 Describir el error encontrado",
    "business_impact": "2.2 Impacto en el negocio",
    "dependencies": "3. Dependencias",
    "operation_errors": "4. Errores Presentados durante la Operaci\u00f3n",
    "behavior": "4.1 Comportamiento",
    "actions_and_steps": "4.2 Acciones y pasos a seguir",
    "observations": "4.3 Observaciones",
    "definitive_solution": "4.4 Soluci\u00f3n definitiva",
    "evidence": "Evidencia",
}

ACCENT_RED = RGBColor(0xD9, 0x19, 0x20)
ACCENT_GRAY = RGBColor(0x66, 0x66, 0x66)
BLACK = RGBColor(0x00, 0x00, 0x00)
LIGHT_GRAY_FILL = "EDEDED"
TABLE_RED_FILL = "E10600"
TABLE_BORDER_COLOR = "000000"
FOOTER_CODE = "F-PMOTI-85 ECO"
HEADING_FONT = "Arial"
SECTION_TITLE_SIZE = 12
SUBSECTION_TITLE_SIZE = 11
BODY_FONT = "Arial"
BODY_SIZE = 10
LINE_SPACING = 1.15
BULLET_PATTERN = re.compile(r"^(?:[-*•]|[0-9]+[.)])\s+")
SECTION_NUMBER_PATTERN = re.compile(r"^\d+(?:\.\d+)*\.?$")
PMO_ICON_PATH = Path(__file__).resolve().parent.parent / "pmo_icon.png"
ARCA_ICON_PATH = Path(__file__).resolve().parent.parent / "arca_icon.png"
TOC_BOOKMARKS = {
    "purpose": "SopTocPurpose",
    "error_overview": "SopTocErrorOverview",
    "dependencies": "SopTocDependencies",
    "operation_errors": "SopTocOperationErrors",
    "evidence": "SopTocEvidence",
}


class DocumentBuildError(RuntimeError):
    """Raised when the SOP document cannot be generated safely."""


class DocxBuilder:
    def __init__(self, template_path: Path | None = None):
        self.template_path = template_path
        self._bookmark_id = 0

    def build(self, sop: SopContent, images: Iterable[InputImage]) -> bytes:
        try:
            self._bookmark_id = 0
            image_list = list(images)
            if self.template_path:
                document = self._load_document()
                populated = self._populate_template(document, sop, image_list)
            else:
                populated = self._build_generated_document(sop, image_list)

            self._configure_header_and_footer(populated)

            stream = BytesIO()
            populated.save(stream)
            return stream.getvalue()
        except DocumentBuildError:
            raise
        except Exception as exc:
            raise DocumentBuildError("The SOP document could not be generated.") from exc

    def _load_document(self) -> DocumentObject:
        if not self.template_path:
            raise DocumentBuildError("No SOP template path was configured.")
        if not self.template_path.exists():
            raise DocumentBuildError("The configured SOP template file was not found.")
        try:
            return Document(str(self.template_path))
        except Exception as exc:
            raise DocumentBuildError("The configured SOP template is invalid.") from exc

    def _build_generated_document(
        self, sop: SopContent, images: list[InputImage]
    ) -> DocumentObject:
        document = Document()
        self._configure_document(document)
        self._configure_header_and_footer(document)
        self._add_cover_page(document, sop)

        toc_section = document.add_section(WD_SECTION_START.NEW_PAGE)
        self._configure_section(toc_section)
        self._configure_header_and_footer(document)
        self._add_table_of_contents_page(
            document, include_evidence=bool(self._visible_images(images))
        )

        body_section = document.add_section(WD_SECTION_START.NEW_PAGE)
        self._configure_section(body_section)
        self._configure_header_and_footer(document)
        self._add_body_content(document, sop, images)
        return document

    def _configure_document(self, document: DocumentObject) -> None:
        self._configure_section(document.sections[0])

    def _configure_section(self, section) -> None:
        section.top_margin = Cm(1.4)
        section.bottom_margin = Cm(1.6)
        section.left_margin = Cm(1.4)
        section.right_margin = Cm(1.4)
        section.header_distance = Cm(0.7)
        section.footer_distance = Cm(1.0)

    def _configure_header_and_footer(self, document: DocumentObject) -> None:
        for section in document.sections:
            section.header.is_linked_to_previous = False
            section.footer.is_linked_to_previous = False
            self._build_header(section)
            self._build_footer(section)

    def _build_header(self, section) -> None:
        header = section.header
        self._clear_container(header)
        width = section.page_width - section.left_margin - section.right_margin
        table = header.add_table(rows=1, cols=2, width=width)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        left_cell = table.cell(0, 0)
        right_cell = table.cell(0, 1)
        left_cell.width = Cm(8.0)
        right_cell.width = Cm(8.0)

        self._set_cell_border(
            left_cell,
            bottom={"val": "single", "sz": 6, "color": "999999"},
        )
        self._set_cell_border(
            right_cell,
            bottom={"val": "single", "sz": 6, "color": "999999"},
        )

        self._add_header_logo(left_cell)

        paragraph = right_cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        run = paragraph.add_run("TECNOLOG\u00cdAS DE INFORMACI\u00d3N")
        self._apply_run_format(run, italic=True, size=9, color=ACCENT_GRAY)

    def _add_header_logo(self, cell: _Cell) -> None:
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT

        if ARCA_ICON_PATH.exists():
            try:
                run = paragraph.add_run()
                run.add_picture(str(ARCA_ICON_PATH), width=Cm(3.2))
                return
            except Exception as exc:
                logger.warning(
                    "Could not load Arca icon from %s", ARCA_ICON_PATH, exc_info=exc
                )
        else:
            logger.warning("Arca icon not found at %s", ARCA_ICON_PATH)

        run = paragraph.add_run("ARCA CONTINENTAL")
        self._apply_run_format(run, bold=True, size=11, color=ACCENT_RED)

    def _build_footer(self, section) -> None:
        footer = section.footer
        self._clear_container(footer)
        width = section.page_width - section.left_margin - section.right_margin
        table = footer.add_table(rows=1, cols=3, width=width)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        widths = [Cm(3.0), Cm(9.0), Cm(4.0)]
        for cell, cell_width in zip(table.rows[0].cells, widths):
            cell.width = cell_width
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

        left_paragraph = table.cell(0, 0).paragraphs[0]
        left_paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = left_paragraph.add_run("P\u00e1g. ")
        self._apply_run_format(run, size=8, color=ACCENT_GRAY)
        self._append_field_run(left_paragraph, "PAGE")

        center_paragraph = table.cell(0, 1).paragraphs[0]
        center_run = center_paragraph.add_run(
            "CONFIDENCIAL - ARCA CONTINENTAL S.A.B. de C.V."
        )
        self._apply_run_format(center_run, size=8, color=ACCENT_GRAY)

        right_paragraph = table.cell(0, 2).paragraphs[0]
        right_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        right_run = right_paragraph.add_run(FOOTER_CODE)
        self._apply_run_format(right_run, size=8, color=ACCENT_GRAY)

    def _add_cover_page(self, document: DocumentObject, sop: SopContent) -> None:
        self._add_spacer(document, 0.3)

        cover_table = document.add_table(rows=1, cols=1)
        cover_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cover_table.autofit = False
        cover_cell = cover_table.cell(0, 0)
        cover_cell.width = Cm(17.0)
        cover_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        self._set_cell_border(
            cover_cell,
            top={"val": "single", "sz": 12, "color": TABLE_BORDER_COLOR},
            bottom={"val": "single", "sz": 12, "color": TABLE_BORDER_COLOR},
            left={"val": "single", "sz": 12, "color": TABLE_BORDER_COLOR},
            right={"val": "single", "sz": 12, "color": TABLE_BORDER_COLOR},
        )
        self._set_cell_margins(cover_cell, top=240, bottom=240, start=360, end=360)

        project_key = self._build_project_key(sop.title)
        app_module = self._infer_application_module(sop)

        self._add_cover_logo(cover_cell)

        p = cover_cell.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run("ERRORES CONOCIDOS")
        self._apply_run_format(r, bold=True, size=18)

        self._add_cover_field(cover_cell, "Nombre del Proyecto", sop.title)
        self._add_cover_field(cover_cell, "Clave del Proyecto", project_key)
        self._add_cover_field(cover_cell, "Aplicaci\u00f3n / M\u00f3dulo", app_module)
        self._add_cover_field(cover_cell, "Elaborado Por", "SOP Assistant API")

        self._add_spacer(document, 0.25)
        self._add_version_table(document)
        self._add_spacer(document, 0.2)
        self._add_note_box(
            document,
            (
                "Documento que genera el l\u00edder de Aplicaciones y lo env\u00eda "
                "al l\u00edder de AMS para revisi\u00f3n. Debe almacenarse como "
                "evidencia de calidad en la herramienta de administraci\u00f3n de "
                "proyectos Project Server (MetaStorm)."
            ),
        )
        self._add_spacer(document, 0.15)
        self._add_note_box(
            document,
            (
                "El objetivo de este documento es tener informaci\u00f3n acerca de "
                "los errores identificados de la aplicaci\u00f3n junto con la "
                "soluci\u00f3n que le corresponde."
            ),
            shaded=True,
        )

    def _add_cover_logo(self, cell: _Cell) -> None:
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

        if PMO_ICON_PATH.exists():
            try:
                run = paragraph.add_run()
                run.add_picture(str(PMO_ICON_PATH), width=Cm(6.2))
                return
            except Exception as exc:
                logger.warning(
                    "Could not load PMO icon from %s", PMO_ICON_PATH, exc_info=exc
                )
        else:
            logger.warning("PMO icon not found at %s", PMO_ICON_PATH)

        run = paragraph.add_run("PMO")
        self._apply_run_format(run, bold=True, size=28)
        run = paragraph.add_run(" | OFICINA DE PROYECTOS")
        self._apply_run_format(run, size=16, color=ACCENT_RED)

    def _add_cover_field(self, cell: _Cell, label: str, value: str) -> None:
        label_paragraph = cell.add_paragraph()
        label_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label_run = label_paragraph.add_run(label)
        self._apply_run_format(label_run, bold=True, size=11)

        value_paragraph = cell.add_paragraph()
        value_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        value_run = value_paragraph.add_run(f"[   {value}   ]")
        self._apply_run_format(value_run, size=11)

    def _add_version_table(self, document: DocumentObject) -> None:
        table = document.add_table(rows=5, cols=4)
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        widths = [Cm(1.5), Cm(3.0), Cm(4.5), Cm(8.0)]
        for row in table.rows:
            for cell, cell_width in zip(row.cells, widths):
                cell.width = cell_width
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

        header_row = table.rows[0].cells
        merged = header_row[0].merge(header_row[3])
        self._set_cell_shading(merged, TABLE_RED_FILL)
        paragraph = merged.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run("Control de Versiones del Documento")
        self._apply_run_format(run, bold=True, size=10, color=RGBColor(0xFF, 0xFF, 0xFF))

        headings = [
            "Versi\u00f3n",
            "Fecha de Actualizaci\u00f3n",
            "Actualizado por",
            "Descripci\u00f3n del Cambio",
        ]
        for cell, text in zip(table.rows[1].cells, headings):
            self._set_cell_shading(cell, TABLE_RED_FILL)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(text)
            self._apply_run_format(
                run, bold=True, size=9, color=RGBColor(0xFF, 0xFF, 0xFF)
            )

        today = datetime.now().strftime("%d/%m/%Y")
        rows = [
            ("1", today, "SOP Assistant API", "Versi\u00f3n inicial generada"),
            ("2", "", "", ""),
            ("3", "", "", ""),
        ]
        for row_index, values in enumerate(rows, start=2):
            for cell, value in zip(table.rows[row_index].cells, values):
                paragraph = cell.paragraphs[0]
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = paragraph.add_run(value)
                self._apply_run_format(run, size=9)

    def _add_note_box(
        self, document: DocumentObject, text: str, shaded: bool = False
    ) -> None:
        table = document.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        cell = table.cell(0, 0)
        cell.width = Cm(17.0)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        self._set_cell_border(
            cell,
            top={"val": "single", "sz": 8, "color": "BFBFBF"},
            bottom={"val": "single", "sz": 8, "color": "BFBFBF"},
            left={"val": "single", "sz": 8, "color": "BFBFBF"},
            right={"val": "single", "sz": 8, "color": "BFBFBF"},
        )
        if shaded:
            self._set_cell_shading(cell, LIGHT_GRAY_FILL)
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        self._apply_run_format(run, bold=True, size=9)

    def _add_body_content(
        self, document: DocumentObject, sop: SopContent, images: list[InputImage]
    ) -> None:
        visible_images = self._visible_images(images)
        title = document.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title.add_run("ERRORES CONOCIDOS")
        self._apply_run_format(run, bold=True, size=18)

        purpose_heading = self._add_section_heading(
            document, SECTION_TITLES["purpose"], level=1
        )
        self._attach_bookmark(purpose_heading, TOC_BOOKMARKS["purpose"])
        self._render_body_blocks(document, "purpose", sop.purpose)

        error_overview_heading = self._add_section_heading(
            document, SECTION_TITLES["error_overview"], level=1
        )
        self._attach_bookmark(
            error_overview_heading, TOC_BOOKMARKS["error_overview"]
        )
        self._add_section_heading(document, SECTION_TITLES["error_description"], level=2)
        self._render_body_blocks(document, "error_description", sop.error_description)
        self._add_section_heading(document, SECTION_TITLES["business_impact"], level=2)
        self._render_body_blocks(document, "business_impact", sop.business_impact)

        dependencies_heading = self._add_section_heading(
            document, SECTION_TITLES["dependencies"], level=1
        )
        self._attach_bookmark(dependencies_heading, TOC_BOOKMARKS["dependencies"])
        self._render_body_blocks(document, "dependencies", sop.dependencies)

        operation_errors_heading = self._add_section_heading(
            document, SECTION_TITLES["operation_errors"], level=1
        )
        self._attach_bookmark(
            operation_errors_heading, TOC_BOOKMARKS["operation_errors"]
        )
        self._add_section_heading(document, SECTION_TITLES["behavior"], level=2)
        self._render_body_blocks(document, "behavior", sop.behavior)
        self._add_section_heading(document, SECTION_TITLES["actions_and_steps"], level=2)
        self._append_steps(document, sop.actions_and_steps)
        self._add_section_heading(document, SECTION_TITLES["observations"], level=2)
        self._render_body_blocks(document, "observations", self._merge_observations(sop))
        self._add_section_heading(document, SECTION_TITLES["definitive_solution"], level=2)
        self._render_body_blocks(document, "definitive_solution", sop.definitive_solution)

        if visible_images:
            evidence_heading = self._add_section_heading(
                document, SECTION_TITLES["evidence"], level=1
            )
            self._attach_bookmark(evidence_heading, TOC_BOOKMARKS["evidence"])
            self._insert_images(document, visible_images)

    def _add_table_of_contents_page(
        self, document: DocumentObject, *, include_evidence: bool
    ) -> None:
        self._enable_field_updates(document)

        title = document.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.LEFT
        title.paragraph_format.space_before = Pt(0)
        title.paragraph_format.space_after = Pt(10)
        run = title.add_run("Contenido")
        self._apply_run_format(
            run,
            bold=True,
            size=16,
            font_name=HEADING_FONT,
            color=BLACK,
        )

        section_keys = [
            "purpose",
            "error_overview",
            "dependencies",
            "operation_errors",
        ]
        if include_evidence:
            section_keys.append("evidence")

        for index, section_key in enumerate(section_keys, start=1):
            self._add_toc_entry(
                document,
                number=index,
                title=self._toc_label(SECTION_TITLES[section_key]),
                bookmark_name=TOC_BOOKMARKS[section_key],
            )

    def _add_toc_entry(
        self,
        document: DocumentObject,
        *,
        number: int,
        title: str,
        bookmark_name: str,
    ) -> None:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Cm(2.7)
        paragraph.paragraph_format.first_line_indent = Cm(-0.7)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.tab_stops.add_tab_stop(
            Cm(15.2),
            WD_TAB_ALIGNMENT.RIGHT,
            WD_TAB_LEADER.DOTS,
        )

        number_run = paragraph.add_run(f"{number}. ")
        self._apply_run_format(number_run, size=12, font_name=BODY_FONT)
        title_run = paragraph.add_run(title)
        self._apply_run_format(title_run, size=12, font_name=BODY_FONT)
        tab_run = paragraph.add_run("\t")
        self._apply_run_format(tab_run, size=12, font_name=BODY_FONT)
        self._append_pageref_run(
            paragraph,
            bookmark_name,
            default_text="3",
            size=12,
            color=BLACK,
        )

    def _toc_label(self, title: str) -> str:
        return re.sub(r"^\d+\.\s*", "", title).strip()

    def _attach_bookmark(self, paragraph: Paragraph, bookmark_name: str) -> None:
        bookmark_id = str(self._bookmark_id)
        self._bookmark_id += 1

        bookmark_start = OxmlElement("w:bookmarkStart")
        bookmark_start.set(qn("w:id"), bookmark_id)
        bookmark_start.set(qn("w:name"), bookmark_name)

        bookmark_end = OxmlElement("w:bookmarkEnd")
        bookmark_end.set(qn("w:id"), bookmark_id)

        paragraph._p.insert(0, bookmark_start)
        paragraph._p.append(bookmark_end)

    def _enable_field_updates(self, document: DocumentObject) -> None:
        settings_element = document.settings.element
        update_fields = settings_element.find(qn("w:updateFields"))
        if update_fields is None:
            update_fields = OxmlElement("w:updateFields")
            settings_element.append(update_fields)
        update_fields.set(qn("w:val"), "true")

    def _append_steps(
        self, document: DocumentObject, steps: list[ResolutionStep]
    ) -> None:
        for index, step in enumerate(steps, start=1):
            step_title = document.add_paragraph()
            step_title.paragraph_format.space_before = Pt(6)
            step_title.paragraph_format.space_after = Pt(3)
            step_title.paragraph_format.line_spacing = LINE_SPACING
            title_run = step_title.add_run(f"{index}. {step.title}")
            self._apply_run_format(
                title_run,
                bold=True,
                size=11,
                font_name=BODY_FONT,
            )

            self._add_labeled_paragraph(
                document, "Sistema / Transacci\u00f3n:", step.system_or_transaction
            )
            self._add_labeled_paragraph(document, "Instrucciones:", step.instructions)
            self._add_labeled_paragraph(document, "Validaciones:", step.validations)
            self._add_labeled_paragraph(
                document, "Resultado esperado:", step.expected_result
            )
            self._add_labeled_paragraph(document, "Excepciones:", step.exceptions)
            self._add_labeled_paragraph(document, "Decisiones (Condicionales):", step.decisions)

    def _populate_template(
        self,
        document: DocumentObject,
        sop: SopContent,
        images: list[InputImage],
    ) -> DocumentObject:
        visible_images = self._visible_images(images)
        self._format_template_headings(document)
        self._replace_placeholder(document, "{{DOCUMENT_TITLE}}", sop.title)
        self._ensure_heading(document, "error_overview", level=1)
        self._insert_section_text(document, "purpose", sop.purpose)
        self._insert_section_text(document, "error_description", sop.error_description)
        self._insert_section_text(document, "business_impact", sop.business_impact)
        self._insert_section_text(document, "dependencies", sop.dependencies)
        self._ensure_heading(document, "operation_errors", level=1)
        self._insert_section_text(document, "behavior", sop.behavior)
        self._insert_steps_into_template(document, sop.actions_and_steps)
        self._insert_section_text(document, "observations", self._merge_observations(sop))
        self._insert_section_text(document, "definitive_solution", sop.definitive_solution)
        self._insert_images(document, visible_images)
        return document

    def _merge_observations(self, sop: SopContent) -> str:
        extras = []
        if sop.assumptions.strip():
            extras.append(f"Supuestos:\n{sop.assumptions.strip()}")
        if sop.source_summary.strip():
            extras.append(f"Resumen de fuentes:\n{sop.source_summary.strip()}")
        if not extras:
            return sop.observations
        return sop.observations + "\n\n" + "\n\n".join(extras)

    def _insert_steps_into_template(
        self, document: DocumentObject, steps: list[ResolutionStep]
    ) -> None:
        anchor = self._find_heading(document, "actions_and_steps")
        if anchor is None:
            anchor = self._ensure_heading(document, "actions_and_steps", level=2)

        cursor = anchor
        for index, step in enumerate(steps, start=1):
            cursor = self._insert_formatted_paragraph_after(
                cursor,
                f"{index}. {step.title}",
                bold=True,
                space_before=6,
                space_after=3,
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Sistema / Transacci\u00f3n: {step.system_or_transaction}"
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Instrucciones: {step.instructions}"
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Validaciones: {step.validations}"
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Resultado esperado: {step.expected_result}"
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Excepciones: {step.exceptions}"
            )
            cursor = self._insert_formatted_paragraph_after(
                cursor, f"Decisiones (Condicionales): {step.decisions}"
            )

    def _insert_images(self, document: DocumentObject, images: list[InputImage]) -> None:
        import base64
        for image in images:
            caption = document.add_paragraph()
            caption.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = caption.add_run(image.filename)
            self._apply_run_format(run, bold=True, size=10)

            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            try:
                run = paragraph.add_run()
                img_bytes = base64.b64decode(image.data)
                run.add_picture(BytesIO(img_bytes), width=Inches(5.8))
            except Exception as exc:
                logger.warning("Skipping unsupported image %s", image.filename, exc_info=exc)
                fallback = paragraph.add_run(f"[Skipped image: {image.filename}]")
                self._apply_run_format(fallback, italic=True, size=10, color=ACCENT_GRAY)

    def _visible_images(self, images: list[InputImage]) -> list[InputImage]:
        return [image for image in images if image.include_in_output]

    def _insert_section_text(
        self, document: DocumentObject, section_key: str, value: str
    ) -> None:
        if not value.strip():
            return

        placeholder = "{{" + section_key.upper() + "}}"
        if self._replace_placeholder(document, placeholder, value):
            return

        anchor = self._find_heading(document, section_key)
        if anchor is None:
            anchor = self._ensure_heading(
                document,
                section_key,
                level=1 if section_key in {"purpose", "dependencies", "operation_errors", "evidence"} else 2,
            )
        self._insert_content_after_anchor(anchor, section_key, value)

    def _ensure_heading(
        self, document: DocumentObject, section_key: str, level: int
    ) -> Paragraph:
        heading = self._find_heading(document, section_key)
        if heading is not None:
            self._format_heading_paragraph(heading, level=level)
            return heading
        paragraph = document.add_heading(level=level)
        paragraph.clear()
        run = paragraph.add_run(SECTION_TITLES[section_key])
        self._apply_run_format(
            run,
            bold=True,
            size=SECTION_TITLE_SIZE if level == 1 else SUBSECTION_TITLE_SIZE,
            font_name=HEADING_FONT,
        )
        self._format_heading_paragraph(paragraph, level=level)
        return paragraph

    def _format_template_headings(self, document: DocumentObject) -> None:
        section_keys = {
            "purpose": 1,
            "error_overview": 1,
            "error_description": 2,
            "business_impact": 2,
            "dependencies": 1,
            "operation_errors": 1,
            "behavior": 2,
            "actions_and_steps": 2,
            "observations": 2,
            "definitive_solution": 2,
            "evidence": 1,
        }
        for section_key, level in section_keys.items():
            heading = self._find_heading(document, section_key)
            if heading is not None:
                self._format_heading_paragraph(heading, level=level)

    def _replace_placeholder(
        self, document: DocumentObject, placeholder: str, value: str
    ) -> bool:
        replaced = False
        for paragraph in document.paragraphs:
            if placeholder in paragraph.text:
                paragraph.text = paragraph.text.replace(placeholder, value)
                replaced = True
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        if placeholder in paragraph.text:
                            paragraph.text = paragraph.text.replace(placeholder, value)
                            replaced = True
        return replaced

    def _find_heading(
        self, document: DocumentObject, section_key: str
    ) -> Paragraph | None:
        aliases = SECTION_ALIASES.get(section_key, [])
        normalized_aliases = {self._normalize(alias) for alias in aliases}
        for paragraph in document.paragraphs:
            normalized = self._normalize(paragraph.text)
            if normalized in normalized_aliases:
                return paragraph
        return None

    def _normalize(self, value: str) -> str:
        normalized = unicodedata.normalize("NFKD", value)
        ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
        lowered = " ".join(ascii_only.lower().split())
        return re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", lowered)

    def _build_project_key(self, title: str) -> str:
        parts = re.findall(r"[A-Za-z0-9]+", title.upper())
        if not parts:
            return "PENDIENTE"
        compact = "".join(parts)
        return compact[:12]

    def _infer_application_module(self, sop: SopContent) -> str:
        for step in sop.actions_and_steps:
            value = step.system_or_transaction.strip()
            if value:
                return value

        dependency_lines = [line.strip("- ").strip() for line in sop.dependencies.splitlines()]
        for line in dependency_lines:
            if line:
                return line[:60]

        return "Por definir"

    def _add_section_heading(
        self, document: DocumentObject, text: str, level: int
    ) -> Paragraph:
        paragraph = document.add_heading(level=level)
        paragraph.clear()
        run = paragraph.add_run(text)
        self._apply_run_format(
            run,
            bold=True,
            size=SECTION_TITLE_SIZE if level == 1 else SUBSECTION_TITLE_SIZE,
            font_name=HEADING_FONT,
        )
        self._format_heading_paragraph(paragraph, level=level)
        return paragraph

    def _add_body_paragraph(self, document: DocumentObject, text: str) -> Paragraph:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.first_line_indent = Cm(0.6)
        paragraph.paragraph_format.space_after = Pt(6)
        paragraph.paragraph_format.line_spacing = LINE_SPACING
        run = paragraph.add_run(text)
        self._apply_run_format(run, size=BODY_SIZE, font_name=BODY_FONT)
        return paragraph

    def _add_labeled_paragraph(
        self, document: DocumentObject, label: str, value: str
    ) -> Paragraph:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        paragraph.paragraph_format.left_indent = Cm(0.4)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = LINE_SPACING
        label_run = paragraph.add_run(f"{label} ")
        self._apply_run_format(label_run, bold=True, size=BODY_SIZE, font_name=BODY_FONT)
        value_run = paragraph.add_run(value)
        self._apply_run_format(value_run, size=BODY_SIZE, font_name=BODY_FONT)
        return paragraph

    def _insert_paragraph_after(self, paragraph: Paragraph, text: str) -> Paragraph:
        new_paragraph = OxmlElement("w:p")
        paragraph._p.addnext(new_paragraph)
        created = Paragraph(new_paragraph, paragraph._parent)
        if text:
            run = created.add_run(text)
            self._apply_run_format(run, size=BODY_SIZE, font_name=BODY_FONT)
        return created

    def _insert_formatted_paragraph_after(
        self,
        paragraph: Paragraph,
        text: str,
        *,
        alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
        bold: bool = False,
        left_indent_cm: float = 0,
        first_line_indent_cm: float = 0,
        space_before: int = 0,
        space_after: int = 4,
    ) -> Paragraph:
        created = self._insert_paragraph_after(paragraph, self._clean_inline_text(text))
        created.alignment = alignment
        if left_indent_cm:
            created.paragraph_format.left_indent = Cm(left_indent_cm)
        if first_line_indent_cm:
            created.paragraph_format.first_line_indent = Cm(first_line_indent_cm)
        created.paragraph_format.space_before = Pt(space_before)
        created.paragraph_format.space_after = Pt(space_after)
        created.paragraph_format.line_spacing = LINE_SPACING
        for run in created.runs:
            self._apply_run_format(
                run,
                bold=bold,
                size=BODY_SIZE,
                font_name=BODY_FONT,
            )
        return created

    def _apply_run_format(
        self,
        run,
        *,
        bold: bool = False,
        italic: bool = False,
        size: int = 10,
        color: RGBColor | None = None,
        font_name: str = "Arial",
    ) -> None:
        run.bold = bold
        run.italic = italic
        run.font.name = font_name
        r_pr = run._element.get_or_add_rPr()
        r_fonts = r_pr.rFonts
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.append(r_fonts)
        r_fonts.set(qn("w:ascii"), font_name)
        r_fonts.set(qn("w:hAnsi"), font_name)
        r_fonts.set(qn("w:eastAsia"), font_name)
        r_fonts.set(qn("w:cs"), font_name)
        run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color

    def _format_heading_paragraph(self, paragraph: Paragraph, level: int) -> None:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_before = Pt(8 if level == 1 else 4)
        paragraph.paragraph_format.space_after = Pt(8 if level == 1 else 4)
        paragraph.paragraph_format.line_spacing = 1.0
        for run in paragraph.runs:
            self._apply_run_format(
                run,
                bold=True,
                size=SECTION_TITLE_SIZE if level == 1 else SUBSECTION_TITLE_SIZE,
                font_name=HEADING_FONT,
                color=BLACK,
            )
        self._set_paragraph_bottom_border(
            paragraph,
            size=12 if level == 1 else 0,
            color=TABLE_BORDER_COLOR,
        )

    def _set_paragraph_bottom_border(
        self,
        paragraph: Paragraph,
        *,
        size: int,
        color: str,
    ) -> None:
        p_pr = paragraph._p.get_or_add_pPr()
        p_bdr = p_pr.first_child_found_in("w:pBdr")
        if p_bdr is None:
            p_bdr = OxmlElement("w:pBdr")
            p_pr.append(p_bdr)

        bottom = p_bdr.find(qn("w:bottom"))
        if size <= 0:
            if bottom is not None:
                p_bdr.remove(bottom)
            return

        if bottom is None:
            bottom = OxmlElement("w:bottom")
            p_bdr.append(bottom)
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), str(size))
        bottom.set(qn("w:space"), "1")
        bottom.set(qn("w:color"), color)

    def _render_body_blocks(
        self, document: DocumentObject, section_key: str, text: str
    ) -> None:
        for block_type, content in self._build_content_blocks(section_key, text):
            if block_type == "bullet":
                self._add_bullet_paragraph(document, content)
            else:
                self._add_body_paragraph(document, content)

    def _insert_content_after_anchor(
        self, anchor: Paragraph, section_key: str, text: str
    ) -> Paragraph:
        cursor = anchor
        for block_type, content in self._build_content_blocks(section_key, text):
            if block_type == "bullet":
                cursor = self._insert_formatted_paragraph_after(
                    cursor,
                    f"- {content}",
                    alignment=WD_ALIGN_PARAGRAPH.LEFT,
                    left_indent_cm=0.6,
                    first_line_indent_cm=-0.35,
                    space_after=3,
                )
            else:
                cursor = self._insert_formatted_paragraph_after(
                    cursor,
                    content,
                    alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
                    first_line_indent_cm=0.6,
                    space_after=6,
                )
        return cursor

    def _add_bullet_paragraph(self, document: DocumentObject, text: str) -> Paragraph:
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.left_indent = Cm(0.6)
        paragraph.paragraph_format.first_line_indent = Cm(-0.35)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = LINE_SPACING
        run = paragraph.add_run(f"- {text}")
        self._apply_run_format(run, size=BODY_SIZE, font_name=BODY_FONT)
        return paragraph

    def _build_content_blocks(
        self, section_key: str, text: str
    ) -> list[tuple[str, str]]:
        blocks: list[tuple[str, str]] = []
        current_paragraph: list[str] = []

        for raw_line in text.splitlines():
            line = self._clean_inline_text(raw_line)
            if not line:
                if current_paragraph:
                    blocks.append(("paragraph", " ".join(current_paragraph)))
                    current_paragraph = []
                continue
            if self._is_redundant_heading_line(section_key, line):
                if current_paragraph:
                    blocks.append(("paragraph", " ".join(current_paragraph)))
                    current_paragraph = []
                continue
            if self._is_bullet_line(line):
                if current_paragraph:
                    blocks.append(("paragraph", " ".join(current_paragraph)))
                    current_paragraph = []
                blocks.append(("bullet", self._strip_bullet_prefix(line)))
                continue
            current_paragraph.append(line)

        if current_paragraph:
            blocks.append(("paragraph", " ".join(current_paragraph)))

        return blocks or [("paragraph", self._clean_inline_text(text))]

    def _is_bullet_line(self, line: str) -> bool:
        return bool(BULLET_PATTERN.match(line))

    def _strip_bullet_prefix(self, line: str) -> str:
        return self._clean_inline_text(BULLET_PATTERN.sub("", line, count=1))

    def _is_redundant_heading_line(self, section_key: str, line: str) -> bool:
        normalized = self._normalize(line)
        if not normalized:
            return True
        if SECTION_NUMBER_PATTERN.fullmatch(normalized):
            return True

        candidate_titles = {
            self._normalize(SECTION_TITLES[section_key]),
            *[self._normalize(alias) for alias in SECTION_ALIASES.get(section_key, [])],
        }
        if section_key in {"error_description", "business_impact"}:
            candidate_titles.add(self._normalize(SECTION_TITLES["error_overview"]))
        return normalized in candidate_titles

    def _clean_inline_text(self, text: str) -> str:
        compact = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
        return re.sub(r"\s+([,.;:])", r"\1", compact)

    def _clear_container(self, container) -> None:
        element = container._element
        for child in list(element):
            element.remove(child)

    def _set_cell_border(self, cell: _Cell, **kwargs) -> None:
        tc = cell._tc
        tc_pr = tc.get_or_add_tcPr()
        borders = tc_pr.first_child_found_in("w:tcBorders")
        if borders is None:
            borders = OxmlElement("w:tcBorders")
            tc_pr.append(borders)

        for edge in ("left", "top", "right", "bottom"):
            edge_data = kwargs.get(edge)
            if not edge_data:
                continue
            element = borders.find(qn(f"w:{edge}"))
            if element is None:
                element = OxmlElement(f"w:{edge}")
                borders.append(element)
            for key, value in edge_data.items():
                element.set(qn(f"w:{key}"), str(value))

    def _set_cell_shading(self, cell: _Cell, fill: str) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        shading = tc_pr.first_child_found_in("w:shd")
        if shading is None:
            shading = OxmlElement("w:shd")
            tc_pr.append(shading)
        shading.set(qn("w:fill"), fill)

    def _set_cell_margins(
        self,
        cell: _Cell,
        *,
        top: int = 0,
        bottom: int = 0,
        start: int = 0,
        end: int = 0,
    ) -> None:
        tc_pr = cell._tc.get_or_add_tcPr()
        margins = tc_pr.first_child_found_in("w:tcMar")
        if margins is None:
            margins = OxmlElement("w:tcMar")
            tc_pr.append(margins)

        for name, value in {
            "top": top,
            "bottom": bottom,
            "start": start,
            "end": end,
        }.items():
            element = margins.find(qn(f"w:{name}"))
            if element is None:
                element = OxmlElement(f"w:{name}")
                margins.append(element)
            element.set(qn("w:w"), str(value))
            element.set(qn("w:type"), "dxa")

    def _append_field_run(self, paragraph: Paragraph, field_name: str) -> None:
        run = paragraph.add_run()
        self._apply_run_format(run, size=8, color=ACCENT_GRAY)
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        instr.text = field_name
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run._r.append(begin)
        run._r.append(instr)
        run._r.append(end)

    def _append_pageref_run(
        self,
        paragraph: Paragraph,
        bookmark_name: str,
        *,
        default_text: str,
        size: int,
        color: RGBColor,
    ) -> None:
        begin_run = paragraph.add_run()
        self._apply_run_format(begin_run, size=size, color=color)
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        begin_run._r.append(begin)

        instruction_run = paragraph.add_run()
        self._apply_run_format(instruction_run, size=size, color=color)
        instruction = OxmlElement("w:instrText")
        instruction.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        instruction.text = f"PAGEREF {bookmark_name} \\h"
        instruction_run._r.append(instruction)

        separator_run = paragraph.add_run()
        self._apply_run_format(separator_run, size=size, color=color)
        separator = OxmlElement("w:fldChar")
        separator.set(qn("w:fldCharType"), "separate")
        separator_run._r.append(separator)

        result_run = paragraph.add_run(default_text)
        self._apply_run_format(result_run, size=size, color=color)

        end_run = paragraph.add_run()
        self._apply_run_format(end_run, size=size, color=color)
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        end_run._r.append(end)

    def _add_spacer(self, document: DocumentObject, height_cm: float) -> None:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.space_before = Pt(0)
        run = paragraph.add_run()
        run.add_break()
        paragraph.paragraph_format.line_spacing = Pt(height_cm * 28.35)
