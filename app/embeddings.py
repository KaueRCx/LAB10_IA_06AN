"""Geração de embeddings com modelos do HuggingFace (sentence-transformers)."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Interface mínima que qualquer gerador de embeddings deve seguir."""

    model_name: str

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class HuggingFaceEmbedder:
    """Wrapper sobre `sentence_transformers.SentenceTransformer`.

    O modelo é baixado do HuggingFace Hub na primeira execução e fica em cache
    local (~/.cache/huggingface). Depois disso tudo roda 100% offline.
    O carregamento é preguiçoso (lazy) para a API subir rápido.
    """

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load()
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        dim = getter()
        if dim is None:  # alguns modelos não informam; calcula na prática
            dim = int(model.encode(["dim"], convert_to_numpy=True).shape[1])
        return int(dim)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashEmbedder:
    """Embedder determinístico e leve (sem rede). Útil para testes e CI.

    Usa "feature hashing" de palavras: textos que compartilham palavras ficam
    próximos. Não substitui um modelo real, mas permite testar o pipeline.
    """

    def __init__(self, dim: int = 64):
        self.model_name = f"hash-embedder-{dim}"
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                out[i, h % self._dim] += 1.0 if (h >> 8) % 2 else -1.0
        return out
