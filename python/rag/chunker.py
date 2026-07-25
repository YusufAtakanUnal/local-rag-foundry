"""Document parsing and chunking (mirrors src/chunker.js)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import config

_FRONT_MATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass
class Chunk:
    doc_id: str
    title: str
    category: str
    chunk_index: int
    content: str


def parse_front_matter(raw: str) -> Tuple[Dict[str, str], str]:
    """Parse a leading `--- ... ---` block of simple key: value lines."""
    meta: Dict[str, str] = {}
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        return meta, raw
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            meta[key] = value
    return meta, raw[match.end():]


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    start = 0
    while start < len(words):
        piece = words[start:start + chunk_size]
        if not piece:
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def _derive_title(body: str) -> str | None:
    m = _H1_RE.search(body)
    return m.group(1).strip() if m else None


def document_to_chunks(raw: str, file_name: str) -> List[Chunk]:
    """Turn a raw document into structured chunk records."""
    meta, body = parse_front_matter(raw)
    base = re.sub(r"\.(md|markdown|txt)$", "", file_name, flags=re.IGNORECASE)
    doc_id = meta.get("id") or base
    title = meta.get("title") or _derive_title(body) or base
    category = meta.get("category") or "General"
    return [
        Chunk(doc_id=doc_id, title=title, category=category,
              chunk_index=i, content=content.strip())
        for i, content in enumerate(chunk_text(body))
    ]
