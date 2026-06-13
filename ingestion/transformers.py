"""Transforms clean and normalise raw document text before chunking."""

import re
import unicodedata

from ingestion.extractors import RawDocument


class TextTransformer:
    """Applies a deterministic sequence of cleaning steps to document text."""

    def transform(self, doc: RawDocument) -> RawDocument:
        text = doc.content
        text = self._strip_html(text)
        text = self._normalize_unicode(text)
        text = self._normalize_whitespace(text)
        return RawDocument(id=doc.id, content=text.strip(), metadata=doc.metadata)

    # -- private helpers -------------------------------------------------------

    def _strip_html(self, text: str) -> str:
        return re.sub(r"<[^>]+>", " ", text)

    def _normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def _normalize_whitespace(self, text: str) -> str:
        return re.sub(r"\s+", " ", text)
