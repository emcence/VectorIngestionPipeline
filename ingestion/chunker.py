"""Text chunking strategies with configurable size and overlap."""

from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    doc_id: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


class RecursiveChunker:
    """Splits text by progressively finer separators until chunks fit the target size.

    Separator hierarchy: paragraph break → line break → sentence → word → character.
    Overlap retains the tail of the previous chunk so context spans boundaries.
    """

    _SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, doc_id: str, metadata: dict | None = None) -> list[Chunk]:
        raw = self._merge(_split_recursive(text, self._SEPARATORS, self.chunk_size))
        return [
            Chunk(
                id=f"{doc_id}__chunk_{i}",
                text=chunk_text,
                doc_id=doc_id,
                chunk_index=i,
                metadata=dict(metadata or {}),
            )
            for i, chunk_text in enumerate(raw)
        ]

    def _merge(self, splits: list[str]) -> list[str]:
        """Greedily merge splits into chunks no larger than chunk_size with overlap."""
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            if current and current_len + split_len + 1 > self.chunk_size:
                chunks.append(" ".join(current))
                # Trim current from the front until overlap budget is respected.
                while current and current_len > self.chunk_overlap:
                    removed = current.pop(0)
                    current_len -= len(removed) + 1
            current.append(split)
            current_len += split_len + 1

        if current:
            chunks.append(" ".join(current))

        return chunks


def _split_recursive(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Recursively split text, trying each separator in order."""
    if not text:
        return []

    for sep in separators:
        if sep == "":
            # Final fallback: hard split by character count.
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

        parts = [p for p in text.split(sep) if p.strip()]
        if len(parts) <= 1:
            continue

        result: list[str] = []
        for part in parts:
            if len(part) <= chunk_size:
                result.append(part.strip())
            else:
                result.extend(_split_recursive(part, separators[separators.index(sep) + 1 :], chunk_size))
        return result

    return [text]
