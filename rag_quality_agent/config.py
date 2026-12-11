"""Project settings, loaded from environment and an optional local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    papers_dir: Path = ROOT / "papers"
    runtime_dir: Path = ROOT / ".runtime"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    device: str = "auto"
    chunk_tokens: int = 160
    chunk_overlap: int = 32
    top_k: int = 5
    dense_candidates: int = 10
    keyword_candidates: int = 10
    rrf_k: int = 60
    max_steps: int = 4
    openai_model: str = "gpt-4.1-mini"

    def __post_init__(self) -> None:
        if self.chunk_tokens < 1 or not 0 <= self.chunk_overlap < self.chunk_tokens:
            raise ValueError("Require CHUNK_TOKENS >= 1 and 0 <= CHUNK_OVERLAP < CHUNK_TOKENS.")
        if not 1 <= self.top_k <= 20:
            raise ValueError("TOP_K must be between 1 and 20.")
        if self.max_steps < 1:
            raise ValueError("MAX_STEPS must be at least 1.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("MODEL_DEVICE must be auto, cpu, cuda, or mps.")

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            papers_dir=Path(os.getenv("PAPERS_DIR", str(defaults.papers_dir))).expanduser().resolve(),
            runtime_dir=Path(os.getenv("RUNTIME_DIR", str(defaults.runtime_dir))).expanduser().resolve(),
            embedding_model=os.getenv("EMBEDDING_MODEL", defaults.embedding_model),
            embedding_revision=os.getenv("EMBEDDING_REVISION", defaults.embedding_revision),
            device=os.getenv("MODEL_DEVICE", defaults.device),
            chunk_tokens=int(os.getenv("CHUNK_TOKENS", str(defaults.chunk_tokens))),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", str(defaults.chunk_overlap))),
            top_k=int(os.getenv("TOP_K", str(defaults.top_k))),
            dense_candidates=int(os.getenv("DENSE_CANDIDATES", "10")),
            keyword_candidates=int(os.getenv("KEYWORD_CANDIDATES", "10")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            max_steps=int(os.getenv("MAX_STEPS", str(defaults.max_steps))),
            openai_model=os.getenv("OPENAI_MODEL", defaults.openai_model),
        )
