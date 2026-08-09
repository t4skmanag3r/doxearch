import shutil
from pathlib import Path

import pytest

from doxearch.doc_index.sqlite_index.sqlite_index import SQLiteIndex
from doxearch.doxearch import Doxearch
from doxearch.tokenizer.tokenizer import Tokenizer


class FakeTokenizer(Tokenizer):
    """Minimal Tokenizer that records tokenize_batch calls instead of running spaCy."""

    def __init__(self):
        self.calls: list[tuple[int, list[str]]] = []

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def tokenize_batch(
        self, texts: list[str], n_process: int = 1
    ) -> list[list[str]]:
        self.calls.append((n_process, list(texts)))
        return [text.split() for text in texts]


@pytest.fixture
def temp_db_path(tmp_path):
    """Create a temporary database path for testing."""
    return str(tmp_path / "test_doxearch.db")


@pytest.fixture
def index(temp_db_path):
    """Create a fresh SQLiteIndex instance for each test."""
    return SQLiteIndex(db_path=temp_db_path)


@pytest.fixture
def fake_tokenizer():
    """Fixture to provide a FakeTokenizer instance."""
    return FakeTokenizer()


@pytest.fixture
def example_documents_dir():
    """Fixture to provide the path to the example documents directory."""
    return Path(__file__).parent / "test_doc_parser" / "example_documents"


@pytest.fixture
def doxearch_instance(tmp_path, index, fake_tokenizer):
    """Create a Doxearch instance wired up with a FakeTokenizer and real SQLiteIndex."""
    return Doxearch(folder_path=tmp_path, index=index, tokenizer=fake_tokenizer)


def _make_files(
    tmp_path: Path, example_documents_dir: Path, pdf_count: int, docx_count: int
) -> list[Path]:
    """Copy the example pdf/docx documents into tmp_path under distinct names."""
    files = []
    for i in range(pdf_count):
        dest = tmp_path / f"doc_pdf_{i}.pdf"
        shutil.copy(example_documents_dir / "pdf.pdf", dest)
        files.append(dest)
    for i in range(docx_count):
        dest = tmp_path / f"doc_docx_{i}.docx"
        shutil.copy(example_documents_dir / "docx.docx", dest)
        files.append(dest)
    return files


def test_process_and_index_documents_below_threshold_uses_n_process_1(
    doxearch_instance, fake_tokenizer, tmp_path, example_documents_dir, monkeypatch
):
    """Test that tokenize_batch falls back to n_process=1 below the per-worker threshold."""
    # parse_workers = max(1, min(cpu_count - 1, 4)) = 2
    monkeypatch.setattr("os.cpu_count", lambda: 3)
    # threshold = parse_workers * _MIN_DOCS_PER_TOKENIZE_WORKER = 2 * 2 = 4
    monkeypatch.setattr(Doxearch, "_MIN_DOCS_PER_TOKENIZE_WORKER", 2)

    files = _make_files(tmp_path, example_documents_dir, pdf_count=2, docx_count=1)
    file_hashes = {str(f): f"hash_{i}" for i, f in enumerate(files)}

    indexed_count, skipped_count, *_ = doxearch_instance._process_and_index_documents(
        files, file_hashes, batch_size=10
    )

    assert indexed_count == 3
    assert skipped_count == 0
    assert len(fake_tokenizer.calls) == 1

    n_process, texts = fake_tokenizer.calls[0]
    assert n_process == 1
    assert len(texts) == 3


def test_process_and_index_documents_at_threshold_uses_parse_workers(
    doxearch_instance, fake_tokenizer, tmp_path, example_documents_dir, monkeypatch
):
    """Test that tokenize_batch uses parse_workers as n_process at/above the threshold."""
    # parse_workers = max(1, min(cpu_count - 1, 4)) = 2
    monkeypatch.setattr("os.cpu_count", lambda: 3)
    # threshold = parse_workers * _MIN_DOCS_PER_TOKENIZE_WORKER = 2 * 2 = 4
    monkeypatch.setattr(Doxearch, "_MIN_DOCS_PER_TOKENIZE_WORKER", 2)

    files = _make_files(tmp_path, example_documents_dir, pdf_count=2, docx_count=2)
    file_hashes = {str(f): f"hash_{i}" for i, f in enumerate(files)}

    indexed_count, skipped_count, *_ = doxearch_instance._process_and_index_documents(
        files, file_hashes, batch_size=10
    )

    assert indexed_count == 4
    assert skipped_count == 0
    assert len(fake_tokenizer.calls) == 1

    n_process, texts = fake_tokenizer.calls[0]
    assert n_process == 2
    assert len(texts) == 4
