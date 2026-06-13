"""Extractors pull raw documents from heterogeneous sources."""

import csv
import json
import pathlib
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class RawDocument:
    id: str
    content: str
    metadata: dict = field(default_factory=dict)


class JSONExtractor:
    """Extracts documents from a JSON array file."""

    def __init__(self, id_field: str = "id", content_field: str = "content"):
        self.id_field = id_field
        self.content_field = content_field

    def extract(self, path: str) -> Iterator[RawDocument]:
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list):
            records = [records]
        for rec in records:
            yield RawDocument(
                id=str(rec[self.id_field]),
                content=rec[self.content_field],
                metadata={k: v for k, v in rec.items() if k not in (self.id_field, self.content_field)},
            )


class CSVExtractor:
    """Extracts documents from a CSV file."""

    def __init__(self, id_col: str = "id", content_col: str = "content"):
        self.id_col = id_col
        self.content_col = content_col

    def extract(self, path: str) -> Iterator[RawDocument]:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yield RawDocument(
                    id=row[self.id_col],
                    content=row[self.content_col],
                    metadata={k: v for k, v in row.items() if k not in (self.id_col, self.content_col)},
                )


class PlainTextExtractor:
    """Treats each file as a single document. The file stem becomes the doc id."""

    def extract(self, path: str) -> Iterator[RawDocument]:
        p = pathlib.Path(path)
        yield RawDocument(
            id=p.stem,
            content=p.read_text(encoding="utf-8"),
            metadata={"filename": p.name, "suffix": p.suffix},
        )
