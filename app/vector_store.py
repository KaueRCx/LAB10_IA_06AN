"""Banco de dados vetorial local, persistido em disco.

Estrutura no disco (uma pasta por coleção):

    data/
      <colecao>/
        meta.json        -> nome, métrica, dimensão, modelo
        records.json     -> ids, documentos e metadados
        embeddings.npy   -> matriz float32 (n, dim)

A busca é exata (brute force) com NumPy, o que é rápido até centenas de
milhares de vetores numa máquina comum.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embeddings import Embedder

METRICS = ("cosine", "dot", "l2")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,62}$")


class VectorDBError(Exception):
    """Erro base do banco vetorial."""


class CollectionNotFound(VectorDBError):
    pass


class CollectionExists(VectorDBError):
    pass


@dataclass
class SearchResult:
    id: str
    document: str
    metadata: dict[str, Any]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "document": self.document,
            "metadata": self.metadata,
            "score": self.score,
        }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"))


def _matches(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    """Filtro simples por metadados.

    Exemplos:
        {"fonte": "wiki"}                       igualdade
        {"ano": {"$gte": 2020}}                 comparação ($gt, $gte, $lt, $lte, $ne)
        {"tag": {"$in": ["a", "b"]}}            pertence à lista
    """
    if not where:
        return True
    for key, cond in where.items():
        value = metadata.get(key)
        if isinstance(cond, dict):
            for op, target in cond.items():
                try:
                    if op == "$eq" and value != target:
                        return False
                    if op == "$ne" and value == target:
                        return False
                    if op == "$in" and value not in target:
                        return False
                    if op == "$nin" and value in target:
                        return False
                    if op == "$gt" and not (value is not None and value > target):
                        return False
                    if op == "$gte" and not (value is not None and value >= target):
                        return False
                    if op == "$lt" and not (value is not None and value < target):
                        return False
                    if op == "$lte" and not (value is not None and value <= target):
                        return False
                    if op not in ("$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte"):
                        raise VectorDBError(f"Operador de filtro desconhecido: {op}")
                except TypeError:
                    return False
        elif value != cond:
            return False
    return True


class Collection:
    """Uma coleção de vetores com documentos e metadados associados."""

    def __init__(self, path: Path, name: str, dimension: int, metric: str, model_name: str):
        self.path = path
        self.name = name
        self.dimension = dimension
        self.metric = metric
        self.model_name = model_name
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._vectors = np.zeros((0, dimension), dtype=np.float32)
        self._index: dict[str, int] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ disco
    @classmethod
    def load(cls, path: Path) -> Collection:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        col = cls(path, meta["name"], meta["dimension"], meta["metric"], meta["model_name"])
        records_file = path / "records.json"
        vectors_file = path / "embeddings.npy"
        if records_file.exists() and vectors_file.exists():
            records = json.loads(records_file.read_text(encoding="utf-8"))
            col._ids = records["ids"]
            col._documents = records["documents"]
            col._metadatas = records["metadatas"]
            col._vectors = np.load(vectors_file).astype(np.float32, copy=False)
            col._index = {id_: i for i, id_ in enumerate(col._ids)}
            if len(col._ids) != col._vectors.shape[0]:
                raise VectorDBError(f"Coleção '{col.name}' corrompida: tamanhos divergentes")
        return col

    def save(self) -> None:
        with self._lock:
            self.path.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(self.path / "meta.json", self.info(include_count=False))
            _atomic_write_json(
                self.path / "records.json",
                {"ids": self._ids, "documents": self._documents, "metadatas": self._metadatas},
            )
            tmp = self.path / "embeddings.tmp.npy"
            np.save(tmp, self._vectors)
            os.replace(tmp, self.path / "embeddings.npy")

    # -------------------------------------------------------------- operações
    def info(self, include_count: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "dimension": self.dimension,
            "metric": self.metric,
            "model_name": self.model_name,
        }
        if include_count:
            data["count"] = len(self)
        return data

    def __len__(self) -> int:
        return len(self._ids)

    def _prepare(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if vectors.shape[1] != self.dimension:
            raise VectorDBError(
                f"Dimensão {vectors.shape[1]} incompatível com a coleção ({self.dimension})"
            )
        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors = vectors / norms
        return vectors

    def upsert(
        self,
        embeddings: np.ndarray,
        documents: Sequence[str],
        ids: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str]:
        """Insere ou atualiza registros. Retorna os ids usados."""
        n = len(documents)
        ids = list(ids) if ids is not None else [uuid.uuid4().hex for _ in range(n)]
        metadatas = [dict(m or {}) for m in metadatas] if metadatas is not None else [{}] * n
        if not (len(ids) == len(metadatas) == n):
            raise VectorDBError("ids, documents e metadatas devem ter o mesmo tamanho")
        if len(set(ids)) != len(ids):
            raise VectorDBError("ids duplicados na mesma requisição")
        vectors = self._prepare(embeddings)
        if vectors.shape[0] != n:
            raise VectorDBError("Quantidade de embeddings diferente da de documentos")

        with self._lock:
            new_rows: list[int] = []
            for row, id_ in enumerate(ids):
                pos = self._index.get(id_)
                if pos is None:
                    new_rows.append(row)
                else:  # atualização
                    self._documents[pos] = documents[row]
                    self._metadatas[pos] = dict(metadatas[row])
                    self._vectors[pos] = vectors[row]
            if new_rows:
                start = len(self._ids)
                for offset, row in enumerate(new_rows):
                    self._ids.append(ids[row])
                    self._documents.append(documents[row])
                    self._metadatas.append(dict(metadatas[row]))
                    self._index[ids[row]] = start + offset
                self._vectors = np.vstack([self._vectors, vectors[new_rows]])
            self.save()
        return ids

    def query(
        self, embedding: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        """Retorna os `k` registros mais similares ao vetor de consulta."""
        if k <= 0:
            return []
        q = self._prepare(embedding)[0]
        with self._lock:
            if not self._ids:
                return []
            if where:
                mask = np.array([_matches(m, where) for m in self._metadatas], dtype=bool)
                candidates = np.nonzero(mask)[0]
            else:
                candidates = np.arange(len(self._ids))
            if candidates.size == 0:
                return []
            # Sem filtro, usa a matriz direto (indexar copiaria todos os vetores a cada busca)
            vecs = self._vectors[candidates] if where else self._vectors
            if self.metric == "l2":
                # ||v - q||² = ||v||² - 2 v·q + ||q||², sem alocar a matriz (v - q)
                sq = np.einsum("ij,ij->i", vecs, vecs) - 2 * (vecs @ q) + q @ q
                # score = -distância (maior é melhor), devolvemos a distância positiva
                scores = -np.sqrt(np.maximum(sq, 0))
            else:  # cosine (vetores já normalizados) ou dot
                scores = vecs @ q
            k = min(k, candidates.size)
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            results = []
            for t in top:
                i = int(candidates[t])
                score = float(scores[t])
                results.append(
                    SearchResult(
                        id=self._ids[i],
                        document=self._documents[i],
                        metadata=self._metadatas[i],
                        score=-score if self.metric == "l2" else score,
                    )
                )
            return results

    def get(
        self,
        ids: Iterable[str] | None = None,
        limit: int = 100,
        offset: int = 0,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if ids is not None:
                positions = [self._index[i] for i in ids if i in self._index]
            else:
                positions = [i for i, m in enumerate(self._metadatas) if _matches(m, where)]
                positions = positions[offset : offset + limit]
            return [
                {"id": self._ids[p], "document": self._documents[p], "metadata": self._metadatas[p]}
                for p in positions
            ]

    def delete(self, ids: Iterable[str]) -> int:
        with self._lock:
            to_remove = {self._index[i] for i in ids if i in self._index}
            if not to_remove:
                return 0
            keep = [i for i in range(len(self._ids)) if i not in to_remove]
            self._ids = [self._ids[i] for i in keep]
            self._documents = [self._documents[i] for i in keep]
            self._metadatas = [self._metadatas[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else self._vectors[:0]
            self._index = {id_: i for i, id_ in enumerate(self._ids)}
            self.save()
            return len(to_remove)


class VectorDB:
    """Gerencia várias coleções e integra o modelo de embeddings."""

    def __init__(self, data_dir: str | Path, embedder: Embedder):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._collections: dict[str, Collection] = {}
        self._lock = threading.RLock()
        self._load_all()

    def _load_all(self) -> None:
        for sub in sorted(self.data_dir.iterdir()):
            if (sub / "meta.json").exists():
                col = Collection.load(sub)
                self._collections[col.name] = col

    # ---------------------------------------------------------- coleções
    def list_collections(self) -> list[dict[str, Any]]:
        with self._lock:
            return [c.info() for c in self._collections.values()]

    def create_collection(self, name: str, metric: str = "cosine") -> Collection:
        if not _NAME_RE.match(name):
            raise VectorDBError(
                "Nome inválido: use letras, números, '_' ou '-' (até 63 caracteres)"
            )
        if metric not in METRICS:
            raise VectorDBError(f"Métrica inválida. Opções: {', '.join(METRICS)}")
        with self._lock:
            if name in self._collections:
                raise CollectionExists(f"Coleção '{name}' já existe")
            col = Collection(
                self.data_dir / name,
                name,
                self.embedder.dimension,
                metric,
                self.embedder.model_name,
            )
            col.save()
            self._collections[name] = col
            return col

    def get_collection(self, name: str) -> Collection:
        col = self._collections.get(name)
        if col is None:
            raise CollectionNotFound(f"Coleção '{name}' não encontrada")
        return col

    def get_or_create_collection(self, name: str, metric: str = "cosine") -> Collection:
        with self._lock:
            if name in self._collections:
                return self._collections[name]
            return self.create_collection(name, metric)

    def delete_collection(self, name: str) -> None:
        with self._lock:
            col = self.get_collection(name)
            shutil.rmtree(col.path, ignore_errors=True)
            del self._collections[name]

    # ---------------------------------------------------- alto nível (texto)
    def _check_model(self, col: Collection) -> None:
        if col.model_name != self.embedder.model_name:
            raise VectorDBError(
                f"A coleção '{col.name}' foi criada com o modelo '{col.model_name}', "
                f"mas o modelo atual é '{self.embedder.model_name}'."
            )

    def add_texts(
        self,
        collection: str,
        texts: Sequence[str],
        ids: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str]:
        col = self.get_collection(collection)
        self._check_model(col)
        if not texts:
            return []
        vectors = self.embedder.encode(texts)
        return col.upsert(vectors, texts, ids=ids, metadatas=metadatas)

    def search(
        self,
        collection: str,
        query: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        col = self.get_collection(collection)
        self._check_model(col)
        vector = self.embedder.encode([query])[0]
        return col.query(vector, k=k, where=where)
