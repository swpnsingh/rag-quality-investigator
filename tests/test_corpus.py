from pathlib import Path

from rag_quality_agent.config import ROOT
from rag_quality_agent.corpus import chunk_pages, extract_pages


class CharacterTokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}


def test_chunks_are_page_bounded_and_keep_overlap():
    pages = [
        {"source_id": "paper-a", "title": "Paper A", "url": "https://example.test/a", "page": 2, "text": "abcdefgh"},
        {"source_id": "paper-a", "title": "Paper A", "url": "https://example.test/a", "page": 3, "text": "ijkl"},
    ]

    chunks = chunk_pages(pages, CharacterTokenizer(), size=5, overlap=2)

    assert [chunk.text for chunk in chunks] == ["abcde", "defgh", "ijkl"]
    assert [chunk.page for chunk in chunks] == [2, 2, 3]
    assert chunks[0].chunk_id == "paper-a-p0002-c0001"
    assert chunks[1].chunk_id == "paper-a-p0002-c0002"


def test_corpus_manifest_checksums_and_pdf_pages():
    records, pages = extract_pages(ROOT / "papers")

    assert [record["source_id"] for record in records] == [
        "dense-passage-retrieval",
        "lost-in-the-middle",
    ]
    assert len(pages) >= 30
    assert all(page["page"] >= 1 and page["text"] for page in pages)
