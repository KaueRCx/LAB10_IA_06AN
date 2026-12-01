"""Divisão de textos longos em pedaços (chunks) com sobreposição."""

from __future__ import annotations

import re

_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Quebra `text` em pedaços de até `chunk_size` caracteres.

    Tenta cortar em fronteiras naturais (parágrafo > linha > frase > palavra)
    e mantém `overlap` caracteres de contexto entre pedaços consecutivos.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve estar em [0, chunk_size)")

    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            for sep in _SEPARATORS:
                cut = window.rfind(sep)
                if cut > chunk_size // 2:  # evita pedaços pequenos demais
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        if overlap:  # começa a sobreposição numa palavra inteira
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1
        start = next_start
    return chunks
