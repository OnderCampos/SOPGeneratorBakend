from __future__ import annotations

import re

from app.schemas.sop import ParsedInput, TextChunk


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text.strip() else 0


class Chunker:
    def __init__(self, max_chars: int = 12000, overlap_chars: int = 1200):
        self.max_chars = max_chars
        self.overlap_chars = min(overlap_chars, max_chars // 2)

    def chunk_parsed_input(self, parsed_input: ParsedInput) -> list[TextChunk]:
        primary_text = parsed_input.extracted_text.strip()
        fallback_text = (parsed_input.user_description or "").strip()
        source_text = primary_text or fallback_text

        if not source_text:
            return [
                TextChunk(
                    chunk_id="chunk-001",
                    sequence=1,
                    text="No textual evidence was extracted from the input.",
                    source_span="chars 1-0",
                    char_count=0,
                    estimated_tokens=0,
                )
            ]

        return self.chunk_text(source_text)

    def chunk_text(self, text: str) -> list[TextChunk]:
        normalized_text = text.replace("\r\n", "\n").strip()
        if len(normalized_text) <= self.max_chars:
            return [self._build_chunk(1, normalized_text, 0, len(normalized_text))]

        blocks = self._split_blocks(normalized_text)
        chunks: list[tuple[int, int, str]] = []
        cursor = 0
        current_parts: list[str] = []
        current_start = 0

        for block in blocks:
            block_start = normalized_text.find(block, cursor)
            if block_start < 0:
                block_start = cursor
            block_end = block_start + len(block)

            candidate_text = "\n\n".join(current_parts + [block]) if current_parts else block
            if current_parts and len(candidate_text) > self.max_chars:
                chunk_text = "\n\n".join(current_parts).strip()
                chunks.append((current_start, cursor, chunk_text))
                current_parts, current_start = self._start_overlap(chunk_text, block_start)
                candidate_text = "\n\n".join(current_parts + [block]) if current_parts else block
                if current_parts and len(candidate_text) > self.max_chars:
                    current_parts, current_start = [], block_start

            if len(block) > self.max_chars:
                oversized_parts = self._split_oversized_block(block)
                for part in oversized_parts:
                    part_start = normalized_text.find(part, cursor)
                    if part_start < 0:
                        part_start = cursor
                    part_end = part_start + len(part)
                    if current_parts:
                        chunk_text = "\n\n".join(current_parts).strip()
                        chunks.append((current_start, cursor, chunk_text))
                        current_parts = []
                    chunks.append((part_start, part_end, part.strip()))
                    current_start = part_end
                    cursor = part_end
                continue

            if not current_parts:
                current_start = block_start
            current_parts.append(block)
            cursor = block_end

        if current_parts:
            chunks.append((current_start, cursor, "\n\n".join(current_parts).strip()))

        return [
            self._build_chunk(index, chunk_text, start, end)
            for index, (start, end, chunk_text) in enumerate(chunks, start=1)
            if chunk_text.strip()
        ]

    def _split_blocks(self, text: str) -> list[str]:
        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        if blocks:
            return blocks
        return [line.strip() for line in text.splitlines() if line.strip()]

    def _split_oversized_block(self, block: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", block.strip())
        if len(sentences) <= 1:
            return [
                block[index : index + self.max_chars].strip()
                for index in range(0, len(block), self.max_chars)
                if block[index : index + self.max_chars].strip()
            ]

        parts: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if current and len(candidate) > self.max_chars:
                parts.append(current.strip())
                current = sentence
            else:
                current = candidate
        if current.strip():
            parts.append(current.strip())
        return parts

    def _start_overlap(self, chunk_text: str, next_start: int) -> tuple[list[str], int]:
        if self.overlap_chars <= 0:
            return [], next_start
        tail = chunk_text[-self.overlap_chars :].strip()
        if not tail:
            return [], next_start
        return [tail], max(0, next_start - len(tail))

    def _build_chunk(self, sequence: int, text: str, start: int, end: int) -> TextChunk:
        cleaned = text.strip()
        return TextChunk(
            chunk_id=f"chunk-{sequence:03d}",
            sequence=sequence,
            text=cleaned,
            source_span=f"chars {start + 1}-{max(end, start)}",
            char_count=len(cleaned),
            estimated_tokens=_estimate_tokens(cleaned),
        )
