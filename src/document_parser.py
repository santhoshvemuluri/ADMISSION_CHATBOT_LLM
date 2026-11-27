"""Document parsing and section-aware chunking for admission brochures."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import List


@dataclass
class DocumentChunk:
    """Represents a parsed chunk from the admission brochure."""
    chunk_id: str
    section: str
    text: str
    metadata: dict


class BrochureParser:
    """Parses structured admission brochure text into clean, indexed chunks."""

    SECTION_PATTERN = re.compile(r"\[SECTION:\s*(.+?)\]", re.IGNORECASE)

    def parse_text(self, raw_text: str) -> List[DocumentChunk]:
        """Split raw brochure text into section-aware DocumentChunk objects."""
        if not raw_text or not raw_text.strip():
            return []

        matches = list(self.SECTION_PATTERN.finditer(raw_text))
        chunks: List[DocumentChunk] = []

        if not matches:
            cleaned = self._clean_text(raw_text)
            if cleaned:
                chunks.append(
                    DocumentChunk(
                        chunk_id="chunk_0",
                        section="General",
                        text=cleaned,
                        metadata={"char_length": len(cleaned)},
                    )
                )
            return chunks

        for idx, match in enumerate(matches):
            section_name = match.group(1).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            body = self._clean_text(raw_text[start:end])
            if not body:
                continue

            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{idx}",
                    section=section_name,
                    text=body,
                    metadata={
                        "section": section_name,
                        "char_length": len(body),
                        "word_count": len(body.split()),
                    },
                )
            )
        return chunks

    def parse_file(self, file_path: Path) -> List[DocumentChunk]:
        """Load and parse a brochure file from disk."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Brochure file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        return self.parse_text(raw_text)

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize whitespace while preserving readable punctuation."""
        return re.sub(r"\s+", " ", text).strip()
