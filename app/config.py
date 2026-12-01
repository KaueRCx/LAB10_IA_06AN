"""Configuração da aplicação via variáveis de ambiente (ou arquivo .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv é opcional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("VDB_DATA_DIR", "./data")))
    model_name: str = field(
        default_factory=lambda: _env(
            "VDB_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
    )
    device: str | None = field(default_factory=lambda: os.getenv("VDB_DEVICE") or None)
    host: str = field(default_factory=lambda: _env("VDB_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("VDB_PORT", "8000")))
    chunk_size: int = field(default_factory=lambda: int(_env("VDB_CHUNK_SIZE", "500")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("VDB_CHUNK_OVERLAP", "50")))


def get_settings() -> Settings:
    return Settings()
