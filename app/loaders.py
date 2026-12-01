"""Extração de texto de arquivos (.txt, .md, .csv, .json, .pdf)."""

from __future__ import annotations

import io
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".html", ".rst"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf"}


def extract_text(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext in TEXT_EXTENSIONS or not ext:
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
    raise ValueError(
        f"Extensão '{ext}' não suportada. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )
