"""Pinned local sentence-transformer embeddings used by the paper retriever."""

from __future__ import annotations

from .config import Settings


class LocalEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None

    @property
    def device(self) -> str:
        if self.settings.device != "auto":
            return self.settings.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.settings.embedding_model,
                revision=self.settings.embedding_revision,
                cache_folder=str(self.settings.runtime_dir / "models"),
                device=self.device,
                trust_remote_code=False,
            )
        return self._model

    @property
    def tokenizer(self):
        return self.model.tokenizer

    def embed(self, texts: list[str]) -> list[list[float]]:
        model = self.model
        limit = model.max_seq_length
        for text in texts:
            token_count = len(model.tokenizer.encode(text, add_special_tokens=True))
            if token_count > limit:
                raise ValueError(f"Embedding input has {token_count} tokens; model limit is {limit}.")
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return vectors.tolist()
