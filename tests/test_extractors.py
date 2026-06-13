import json
import pathlib
import textwrap

import pytest

from ingestion.extractors import CSVExtractor, JSONExtractor, PlainTextExtractor


@pytest.fixture()
def json_file(tmp_path):
    data = [
        {"id": "a", "content": "Hello world", "source": "test"},
        {"id": "b", "content": "Foo bar", "source": "test"},
    ]
    p = tmp_path / "docs.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)


@pytest.fixture()
def csv_file(tmp_path):
    content = textwrap.dedent("""\
        id,content,category
        x,Some text here,tech
        y,Another document,news
    """)
    p = tmp_path / "docs.csv"
    p.write_text(content, encoding="utf-8")
    return str(p)


@pytest.fixture()
def txt_file(tmp_path):
    p = tmp_path / "readme.txt"
    p.write_text("Plain text document content.", encoding="utf-8")
    return str(p)


class TestJSONExtractor:
    def test_yields_all_records(self, json_file):
        docs = list(JSONExtractor().extract(json_file))
        assert len(docs) == 2

    def test_id_and_content_mapped(self, json_file):
        doc = next(JSONExtractor().extract(json_file))
        assert doc.id == "a"
        assert doc.content == "Hello world"

    def test_extra_fields_go_to_metadata(self, json_file):
        doc = next(JSONExtractor().extract(json_file))
        assert doc.metadata["source"] == "test"

    def test_content_field_not_in_metadata(self, json_file):
        doc = next(JSONExtractor().extract(json_file))
        assert "content" not in doc.metadata


class TestCSVExtractor:
    def test_yields_all_rows(self, csv_file):
        docs = list(CSVExtractor().extract(csv_file))
        assert len(docs) == 2

    def test_content_column_used(self, csv_file):
        doc = next(CSVExtractor().extract(csv_file))
        assert "Some text" in doc.content

    def test_metadata_contains_extra_columns(self, csv_file):
        doc = next(CSVExtractor().extract(csv_file))
        assert "category" in doc.metadata


class TestPlainTextExtractor:
    def test_file_stem_is_id(self, txt_file):
        doc = next(PlainTextExtractor().extract(txt_file))
        assert doc.id == "readme"

    def test_full_content_returned(self, txt_file):
        doc = next(PlainTextExtractor().extract(txt_file))
        assert doc.content == "Plain text document content."
