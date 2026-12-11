"""Verify the frozen paper corpus and create page-bounded, citable chunks."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    title: str
    url: str
    page: int
    text: str

    def to_payload(self) -> dict[str, Any]:
        return asdict(self)


def load_manifest(papers_dir: Path) -> list[dict[str, Any]]:
    path = papers_dir / "manifest.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Paper manifest must be a non-empty list: {path}")
    source_ids: set[str] = set()
    files: set[str] = set()
    for record in records:
        source_id = record.get("source_id")
        filename = record.get("file")
        if not source_id or not filename or source_id in source_ids or filename in files:
            raise ValueError("Paper manifest must contain unique source_id and file values.")
        source_ids.add(source_id)
        files.add(filename)
    return records


def extract_pages(papers_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = load_manifest(papers_dir)
    pages: list[dict[str, Any]] = []
    for record in records:
        path = papers_dir / record["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Paper is missing: {path}")
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Paper checksum differs from manifest: {record['file']}")
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(f"Encrypted PDF is not supported: {record['file']}")
        if len(reader.pages) != record["pages"]:
            raise ValueError(f"Page count differs from manifest: {record['file']}")
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(
                    {
                        "source_id": record["source_id"],
                        "title": record["title"],
                        "url": record["url"],
                        "page": number,
                        "text": text,
                    }
                )
    if not pages:
        raise ValueError("No searchable text was extracted from the paper corpus.")
    return records, pages


def chunk_pages(pages: list[dict[str, Any]], tokenizer, size: int = 160, overlap: int = 32) -> list[Chunk]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require size >= 1 and 0 <= overlap < size.")
    chunks: list[Chunk] = []
    for page in pages:
        offsets = tokenizer(
            page["text"],
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )["offset_mapping"]
        for index, start in enumerate(range(0, len(offsets), size - overlap), start=1):
            stop = min(start + size, len(offsets))
            text = page["text"][offsets[start][0] : offsets[stop - 1][1]].strip()
            if text:
                chunks.append(
                    Chunk(
                        chunk_id=f"{page['source_id']}-p{page['page']:04d}-c{index:04d}",
                        source_id=page["source_id"],
                        title=page["title"],
                        url=page["url"],
                        page=page["page"],
                        text=text,
                    )
                )
            if stop == len(offsets):
                break
    if not chunks:
        raise ValueError("No paper chunks were produced.")
    return chunks
