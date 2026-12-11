"""Local Qdrant dense retrieval and BM25 keyword search fused by reciprocal rank."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .config import Settings
from .corpus import Chunk, chunk_pages, extract_pages
from .embeddings import LocalEmbedder


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    rrf_score: float
    dense_score: float | None = None
    keyword_score: float | None = None
    dense_rank: int | None = None
    keyword_rank: int | None = None

    def to_dict(self) -> dict:
        return {
            **self.chunk.to_payload(),
            "rrf_score": self.rrf_score,
            "dense_score": self.dense_score,
            "keyword_score": self.keyword_score,
            "dense_rank": self.dense_rank,
            "keyword_rank": self.keyword_rank,
        }


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fuse_rankings(
    dense: list[tuple[Chunk, float]],
    keyword: list[tuple[Chunk, float]],
    rrf_k: int = 60,
) -> list[Hit]:
    combined: dict[str, dict] = {}
    for rank, (chunk, score) in enumerate(dense, start=1):
        item = combined.setdefault(chunk.chunk_id, {"chunk": chunk, "rrf_score": 0.0})
        item.update(dense_score=score, dense_rank=rank)
        item["rrf_score"] += 1.0 / (rrf_k + rank)
    for rank, (chunk, score) in enumerate(keyword, start=1):
        item = combined.setdefault(chunk.chunk_id, {"chunk": chunk, "rrf_score": 0.0})
        item.update(keyword_score=score, keyword_rank=rank)
        item["rrf_score"] += 1.0 / (rrf_k + rank)
    ranked = sorted(
        combined.values(),
        key=lambda item: (
            -item["rrf_score"],
            item.get("dense_rank", 10**9),
            item.get("keyword_rank", 10**9),
            item["chunk"].chunk_id,
        ),
    )
    return [Hit(**item) for item in ranked]


class PaperRetriever:
    name = "qdrant-local+dense-bm25-rrf"

    def __init__(
        self,
        settings: Settings,
        embedder=None,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or LocalEmbedder(settings)
        settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.records, pages = extract_pages(settings.papers_dir)
        self.chunks = chunk_pages(
            pages,
            self.embedder.tokenizer,
            settings.chunk_tokens,
            settings.chunk_overlap,
        )
        fingerprint = hashlib.sha256(
            (
                "|".join(record["sha256"] for record in self.records)
                + f"|{settings.embedding_model}|{settings.embedding_revision}"
                + f"|page-token-v1|{settings.chunk_tokens}|{settings.chunk_overlap}"
            ).encode()
        ).hexdigest()[:20]
        self.collection = f"paper_chunks_{fingerprint}"
        self.client = client or QdrantClient(path=str(settings.runtime_dir / "qdrant"))
        self._owns_client = client is None
        self._ensure_index()
        self.keyword_index = BM25Okapi([tokenize(chunk.text) for chunk in self.chunks])
        self._chunks_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _ensure_index(self) -> None:
        if self.client.collection_exists(self.collection):
            count = self.client.count(self.collection, exact=True).count
            if count != len(self.chunks):
                raise RuntimeError(
                    f"Cached Qdrant index has {count} points; expected {len(self.chunks)}. "
                    "Remove this project's .runtime/qdrant directory and retry."
                )
            return

        vectors = self.embedder.embed([chunk.text for chunk in self.chunks])
        if len(vectors) != len(self.chunks) or not vectors or not vectors[0]:
            raise ValueError("The embedding model must return one non-empty vector per chunk.")
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("Embedding vectors have inconsistent dimensions.")
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                vector=vector,
                payload=chunk.to_payload(),
            )
            for chunk, vector in zip(self.chunks, vectors, strict=True)
        ]
        for offset in range(0, len(points), 64):
            self.client.upsert(self.collection, points=points[offset : offset + 64], wait=True)

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        if not query.strip():
            return []
        limit = top_k or self.settings.top_k
        vector = self.embedder.embed([query])[0]
        dense_points = self.client.query_points(
            self.collection,
            query=vector,
            limit=self.settings.dense_candidates,
            with_payload=True,
        ).points
        dense = [
            (self._chunks_by_id[point.payload["chunk_id"]], float(point.score))
            for point in dense_points
        ]

        scores = self.keyword_index.get_scores(tokenize(query))
        keyword_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )[: self.settings.keyword_candidates]
        keyword = [
            (self.chunks[index], float(scores[index]))
            for index in keyword_indices
            if scores[index] > 0
        ]
        return fuse_rankings(dense, keyword, self.settings.rrf_k)[:limit]
