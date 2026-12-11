import re

from qdrant_client import QdrantClient

from rag_quality_agent.config import ROOT, Settings
from rag_quality_agent.corpus import Chunk
from rag_quality_agent.retriever import PaperRetriever, fuse_rankings


def chunk(name):
    return Chunk(name, "paper", "Paper title", "https://example.test/paper", 1, name)


def test_rrf_favors_a_chunk_ranked_well_in_both_retrievers():
    dense = [(chunk("a"), 0.9), (chunk("b"), 0.8)]
    keyword = [(chunk("b"), 7.0), (chunk("c"), 2.0)]

    hits = fuse_rankings(dense, keyword)

    assert [hit.chunk.chunk_id for hit in hits] == ["b", "a", "c"]
    assert hits[0].dense_rank == 2
    assert hits[0].keyword_rank == 1
    assert hits[0].dense_score == 0.8
    assert hits[0].keyword_score == 7.0


class WordTokenizer:
    def __call__(self, text, **kwargs):
        return {
            "offset_mapping": [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        }


class FixedEmbedder:
    tokenizer = WordTokenizer()

    def embed(self, texts):
        return [[float(len(text) % 13 + 1), 1.0, 0.5] for text in texts]


def test_qdrant_hybrid_retriever_indexes_and_returns_page_citations(tmp_path):
    settings = Settings(
        papers_dir=ROOT / "papers",
        runtime_dir=tmp_path,
        chunk_tokens=600,
        chunk_overlap=60,
        top_k=5,
    )
    client = QdrantClient(":memory:")
    retriever = PaperRetriever(settings, embedder=FixedEmbedder(), client=client)
    try:
        hits = retriever.search("dense passage retrieval BM25", top_k=5)
        assert hits
        assert any(hit.chunk.source_id == "dense-passage-retrieval" for hit in hits)
        assert all(hit.chunk.page > 0 and hit.chunk.chunk_id for hit in hits)
        assert all(hit.keyword_rank is not None or hit.dense_rank is not None for hit in hits)
    finally:
        client.close()
