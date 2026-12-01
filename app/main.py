"""API REST (FastAPI) + interface web para o banco vetorial."""

from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .chunking import chunk_text
from .config import Settings, get_settings
from .embeddings import Embedder, HuggingFaceEmbedder
from .loaders import extract_text
from .vector_store import (
    CollectionExists,
    CollectionNotFound,
    VectorDB,
    VectorDBError,
)

STATIC_DIR = Path(__file__).parent / "static"


# ----------------------------------------------------------------- schemas
class CollectionCreate(BaseModel):
    name: str = Field(..., examples=["documentos"])
    metric: str = Field("cosine", description="cosine | dot | l2")


class DocumentIn(BaseModel):
    text: str = Field(..., min_length=1)
    id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentsAdd(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1)
    chunk: bool = Field(False, description="Dividir textos longos em pedaços")


class QueryIn(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(5, ge=1, le=100)
    where: dict[str, Any] | None = None


# --------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None, embedder: Embedder | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        emb = embedder or HuggingFaceEmbedder(settings.model_name, device=settings.device)
        app.state.db = VectorDB(settings.data_dir, emb)
        app.state.settings = settings
        yield

    app = FastAPI(
        title="LAB10_IA_06AN",
        description="Banco de dados vetorial local com embeddings do HuggingFace",
        version=__version__,
        lifespan=lifespan,
    )

    def db(request: Request) -> VectorDB:
        return request.app.state.db

    def _handle(exc: Exception):
        if isinstance(exc, CollectionNotFound):
            raise HTTPException(404, str(exc))
        if isinstance(exc, CollectionExists):
            raise HTTPException(409, str(exc))
        if isinstance(exc, (VectorDBError, ValueError)):
            raise HTTPException(400, str(exc))
        raise exc

    def _expand(docs: list[DocumentIn], chunk: bool, s: Settings):
        texts, ids, metas = [], [], []
        for d in docs:
            if chunk:
                base_id = d.id or hashlib.sha1(d.text.encode("utf-8")).hexdigest()[:16]
                pieces = chunk_text(d.text, s.chunk_size, s.chunk_overlap)
                for i, piece in enumerate(pieces):
                    texts.append(piece)
                    ids.append(f"{base_id}-{i}")
                    metas.append({**d.metadata, "parent_id": base_id, "chunk": i})
            else:
                texts.append(d.text)
                ids.append(d.id or hashlib.sha1(d.text.encode("utf-8")).hexdigest()[:16])
                metas.append(d.metadata)
        return texts, ids, metas

    # ---------------------------------------------------------------- rotas
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", tags=["sistema"])
    def health(request: Request):
        d = db(request)
        return {
            "status": "ok",
            "version": __version__,
            "model": d.embedder.model_name,
            "collections": len(d.list_collections()),
        }

    @app.get("/api/collections", tags=["coleções"])
    def list_collections(request: Request):
        return db(request).list_collections()

    @app.post("/api/collections", status_code=201, tags=["coleções"])
    async def create_collection(body: CollectionCreate, request: Request):
        try:
            col = await run_in_threadpool(db(request).create_collection, body.name, body.metric)
            return col.info()
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.get("/api/collections/{name}", tags=["coleções"])
    def get_collection(name: str, request: Request):
        try:
            return db(request).get_collection(name).info()
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.delete("/api/collections/{name}", tags=["coleções"])
    def delete_collection(name: str, request: Request):
        try:
            db(request).delete_collection(name)
            return {"deleted": name}
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.post("/api/collections/{name}/documents", status_code=201, tags=["documentos"])
    async def add_documents(name: str, body: DocumentsAdd, request: Request):
        d = db(request)
        try:
            texts, ids, metas = _expand(body.documents, body.chunk, request.app.state.settings)
            added = await run_in_threadpool(d.add_texts, name, texts, ids, metas)
            return {"added": len(added), "ids": added}
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.post("/api/collections/{name}/upload", status_code=201, tags=["documentos"])
    async def upload_file(
        name: str,
        request: Request,
        file: UploadFile = File(...),
        chunk_size: int | None = Form(None),
        chunk_overlap: int | None = Form(None),
    ):
        s: Settings = request.app.state.settings
        d = db(request)
        try:
            content = await file.read()
            text = await run_in_threadpool(extract_text, file.filename or "arquivo.txt", content)
            overlap = chunk_overlap if chunk_overlap is not None else s.chunk_overlap
            pieces = chunk_text(text, chunk_size or s.chunk_size, overlap)
            if not pieces:
                raise ValueError("Nenhum texto extraído do arquivo")
            digest = hashlib.sha1(content).hexdigest()[:12]
            ids = [f"{digest}-{i}" for i in range(len(pieces))]
            metas = [{"source": file.filename, "chunk": i} for i in range(len(pieces))]
            added = await run_in_threadpool(d.add_texts, name, pieces, ids, metas)
            return {"file": file.filename, "chunks": len(added), "ids": added}
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.get("/api/collections/{name}/documents", tags=["documentos"])
    def list_documents(name: str, request: Request, limit: int = 50, offset: int = 0):
        try:
            col = db(request).get_collection(name)
            return {"total": len(col), "items": col.get(limit=limit, offset=offset)}
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.delete("/api/collections/{name}/documents/{doc_id}", tags=["documentos"])
    def delete_document(name: str, doc_id: str, request: Request):
        try:
            removed = db(request).get_collection(name).delete([doc_id])
            if not removed:
                raise HTTPException(404, f"Documento '{doc_id}' não encontrado")
            return {"deleted": doc_id}
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    @app.post("/api/collections/{name}/query", tags=["busca"])
    async def query(name: str, body: QueryIn, request: Request):
        try:
            results = await run_in_threadpool(db(request).search, name, body.query, body.k, body.where)
            return {"query": body.query, "results": [r.to_dict() for r in results]}
        except Exception as exc:  # noqa: BLE001
            _handle(exc)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()


def run() -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run("app.main:app", host=s.host, port=s.port, reload=False)


if __name__ == "__main__":
    run()
