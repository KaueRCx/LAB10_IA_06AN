"""Interface de linha de comando.

Exemplos:
    python -m app.cli serve
    python -m app.cli create documentos
    python -m app.cli ingest documentos examples/
    python -m app.cli query documentos "o que é um banco vetorial?" -k 3
    python -m app.cli list
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .chunking import chunk_text
from .config import get_settings
from .embeddings import HuggingFaceEmbedder
from .loaders import SUPPORTED_EXTENSIONS, extract_text
from .vector_store import VectorDB, VectorDBError


def _db() -> VectorDB:
    s = get_settings()
    return VectorDB(s.data_dir, HuggingFaceEmbedder(s.model_name, device=s.device))


def cmd_serve(args) -> None:
    import uvicorn

    s = get_settings()
    uvicorn.run(
        "app.main:app",
        host=args.host or s.host,
        port=args.port or s.port,
        reload=args.reload,
    )


def cmd_list(_args) -> None:
    for c in _db().list_collections():
        print(f"{c['name']:<30} {c['count']:>8} docs  dim={c['dimension']}  metric={c['metric']}")


def cmd_create(args) -> None:
    col = _db().create_collection(args.name, args.metric)
    print(f"Coleção criada: {json.dumps(col.info(), ensure_ascii=False)}")


def cmd_delete(args) -> None:
    _db().delete_collection(args.name)
    print(f"Coleção '{args.name}' removida")


def cmd_ingest(args) -> None:
    s = get_settings()
    db = _db()
    db.get_or_create_collection(args.collection)
    paths: list[Path] = []
    for p in map(Path, args.paths):
        if p.is_dir():
            paths += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        else:
            paths.append(p)
    total = 0
    for path in paths:
        content = path.read_bytes()
        text = extract_text(path.name, content)
        pieces = chunk_text(text, args.chunk_size or s.chunk_size, s.chunk_overlap)
        if not pieces:
            continue
        digest = hashlib.sha1(content).hexdigest()[:12]
        ids = [f"{digest}-{i}" for i in range(len(pieces))]
        metas = [{"source": path.as_posix(), "chunk": i} for i in range(len(pieces))]
        db.add_texts(args.collection, pieces, ids, metas)
        total += len(pieces)
        print(f"  + {path} ({len(pieces)} chunks)")
    print(f"Total: {total} chunks em '{args.collection}'")


def cmd_query(args) -> None:
    try:
        where = json.loads(args.where) if args.where else None
    except json.JSONDecodeError as exc:
        raise VectorDBError(f"--where não é um JSON válido: {exc}") from exc
    for r in _db().search(args.collection, args.text, k=args.k, where=where):
        snippet = r.document.replace("\n", " ")[:160]
        print(f"[{r.score:.4f}] {r.id}  {json.dumps(r.metadata, ensure_ascii=False)}\n    {snippet}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vectordb", description="LAB10_IA_06AN")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="Inicia a API + interface web")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("list", help="Lista coleções")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("create", help="Cria uma coleção")
    p.add_argument("name")
    p.add_argument("--metric", default="cosine", choices=["cosine", "dot", "l2"])
    p.set_defaults(func=cmd_create)

    p = sub.add_parser("delete", help="Remove uma coleção")
    p.add_argument("name")
    p.set_defaults(func=cmd_delete)

    p = sub.add_parser("ingest", help="Indexa arquivos/pastas numa coleção")
    p.add_argument("collection")
    p.add_argument("paths", nargs="+")
    p.add_argument("--chunk-size", type=int)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("query", help="Busca semântica")
    p.add_argument("collection")
    p.add_argument("text")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--where", help='Filtro JSON, ex: \'{"source": "a.txt"}\'')
    p.set_defaults(func=cmd_query)

    for stream in (sys.stdout, sys.stderr):  # acentos no console do Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except VectorDBError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
