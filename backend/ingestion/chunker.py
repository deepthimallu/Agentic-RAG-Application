"""
Semantic Chunker
Splits parsed document elements into overlapping semantic chunks.
Preserves document structure metadata for citation and retrieval.
"""

import re
import uuid
from typing import Any

import structlog
from config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class SemanticChunker:
    """
    Semantic chunker that respects document structure.

    Strategy:
    1. Collect elements until chunk_size is reached
    2. Prefer splitting at paragraph / section boundaries
    3. Add overlap from previous chunk for context continuity
    4. Tables are always kept as single chunks (never split)
    5. Rich metadata attached to every chunk
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

    def _count_tokens(self, text: str) -> int:
        """Approximate token count (word-based, ~75% of wordpiece tokens)."""
        return len(text.split())

    def _split_text(self, text: str, max_tokens: int) -> list[str]:
        """Split a long text into segments respecting sentence boundaries."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        segments = []
        current = []
        current_len = 0

        for sentence in sentences:
            sent_len = self._count_tokens(sentence)
            if current_len + sent_len > max_tokens and current:
                segments.append(" ".join(current))
                # Overlap: keep last few sentences
                overlap_sentences = []
                overlap_len = 0
                for s in reversed(current):
                    s_len = self._count_tokens(s)
                    if overlap_len + s_len <= self.chunk_overlap:
                        overlap_sentences.insert(0, s)
                        overlap_len += s_len
                    else:
                        break
                current = overlap_sentences + [sentence]
                current_len = overlap_len + sent_len
            else:
                current.append(sentence)
                current_len += sent_len

        if current:
            segments.append(" ".join(current))

        return segments

    def chunk_elements(
        self,
        elements: list[dict[str, Any]],
        doc_id: str,
        filename: str,
    ) -> list[dict[str, Any]]:
        """
        Convert parsed document elements into semantic chunks.

        Args:
            elements: List of elements from DoclingParser
            doc_id: Parent document ID
            filename: Source filename for citation

        Returns:
            List of chunk dicts with text and rich metadata
        """
        chunks = []
        current_texts = []
        current_len = 0
        current_section = "Introduction"
        current_page = 1
        chunk_index = 0
        overlap_buffer = []

        def _flush_chunk():
            nonlocal chunk_index, current_texts, current_len, overlap_buffer
            if not current_texts:
                return

            text = " ".join(current_texts)
            if not text.strip():
                return

            chunk = {
                "chunk_id": str(uuid.uuid4()),
                "chunk_index": chunk_index,
                "document_id": doc_id,
                "text": text,
                "metadata": {
                    "document_id": doc_id,
                    "filename": filename,
                    "section": current_section,
                    "page": current_page,
                    "chunk_index": chunk_index,
                    "token_count": current_len,
                    "is_table": False,
                },
            }
            chunks.append(chunk)
            chunk_index += 1

            # Prepare overlap for next chunk
            overlap_buffer = []
            overlap_len = 0
            for t in reversed(current_texts):
                t_len = self._count_tokens(t)
                if overlap_len + t_len <= self.chunk_overlap:
                    overlap_buffer.insert(0, t)
                    overlap_len += t_len
                else:
                    break

            current_texts.clear()
            current_len = 0

        for element in elements:
            elem_text = element.get("text", "").strip()
            if not elem_text:
                continue

            # Update context tracking
            if element.get("is_heading"):
                current_section = elem_text
            elif current_section == "Introduction" and element.get("section"):
                current_section = element["section"]

            page = element.get("page", current_page)
            if page:
                current_page = page

            # Tables always become standalone chunks
            if element.get("is_table"):
                _flush_chunk()
                chunks.append({
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": chunk_index,
                    "document_id": doc_id,
                    "text": elem_text,
                    "metadata": {
                        "document_id": doc_id,
                        "filename": filename,
                        "section": current_section,
                        "page": current_page,
                        "chunk_index": chunk_index,
                        "token_count": self._count_tokens(elem_text),
                        "is_table": True,
                    },
                })
                chunk_index += 1
                continue

            elem_len = self._count_tokens(elem_text)

            # If element itself is too long, split it
            if elem_len > self.chunk_size:
                _flush_chunk()
                sub_segments = self._split_text(elem_text, self.chunk_size)
                for seg in sub_segments:
                    seg_len = self._count_tokens(seg)
                    chunks.append({
                        "chunk_id": str(uuid.uuid4()),
                        "chunk_index": chunk_index,
                        "document_id": doc_id,
                        "text": seg,
                        "metadata": {
                            "document_id": doc_id,
                            "filename": filename,
                            "section": current_section,
                            "page": current_page,
                            "chunk_index": chunk_index,
                            "token_count": seg_len,
                            "is_table": False,
                        },
                    })
                    chunk_index += 1
                continue

            # Flush if adding this element exceeds chunk size
            if current_len + elem_len > self.chunk_size and current_texts:
                _flush_chunk()
                # Restore overlap
                if overlap_buffer:
                    current_texts = list(overlap_buffer)
                    current_len = sum(self._count_tokens(t) for t in current_texts)

            current_texts.append(elem_text)
            current_len += elem_len

        # Flush remaining content
        _flush_chunk()

        logger.info(
            "Chunking complete",
            doc_id=doc_id,
            num_chunks=len(chunks),
            avg_tokens=sum(c["metadata"]["token_count"] for c in chunks) // max(len(chunks), 1),
        )
        return chunks

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        filename: str,
        page: int = 1,
        section: str = "Unknown",
    ) -> list[dict[str, Any]]:
        """Fallback: chunk raw text when no element structure is available."""
        segments = self._split_text(text, self.chunk_size)
        chunks = []
        for i, seg in enumerate(segments):
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "chunk_index": i,
                "document_id": doc_id,
                "text": seg,
                "metadata": {
                    "document_id": doc_id,
                    "filename": filename,
                    "section": section,
                    "page": page,
                    "chunk_index": i,
                    "token_count": self._count_tokens(seg),
                    "is_table": False,
                },
            })
        return chunks
