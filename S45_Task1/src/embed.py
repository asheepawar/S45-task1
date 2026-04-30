"""
Metadata-aware chunking and FAISS indexing (sentence-transformers/all-MiniLM-L6-v2).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.document import DocumentObject

_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MAX_CHARS = 1400
_OVERLAP = 200

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def chunk_text(text: str, max_chars: int = _MAX_CHARS, overlap: int = _OVERLAP) -> List[str]:
    """Sliding window chunks for long filings."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def get_embedding(text: str) -> np.ndarray:
    emb = get_model().encode(text, convert_to_numpy=True)
    return emb.astype("float32")


def documents_to_chunks(docs: List[DocumentObject]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        parts = chunk_text(doc.text)
        for i, part in enumerate(parts):
            rows.append(
                {
                    "chunk_id": f"{doc.doc_id}::chunk{i}",
                    "doc_id": doc.doc_id,
                    "event_id": doc.event_id,
                    "filename": doc.filename,
                    "doc_type": doc.doc_type,
                    "official_status": doc.official_status,
                    "text": part,
                    "chunk_index": i,
                }
            )
    return rows


def build_vector_db(
    events: List[Dict[str, Any]],
) -> Tuple[faiss.IndexFlatL2, List[Dict[str, Any]]]:
    """Flatten all event docs into chunks, embed, return FAISS index + metadata list (aligned to vectors)."""
    all_chunks: List[Dict[str, Any]] = []
    for event in events:
        for doc in event["docs"]:
            if isinstance(doc, DocumentObject):
                d = doc
            else:
                d = DocumentObject.from_dict(doc)
            all_chunks.extend(documents_to_chunks([d]))

    if not all_chunks:
        dim = get_model().get_sentence_embedding_dimension()
        index = faiss.IndexFlatL2(dim)
        return index, []

    embeddings = np.stack([get_embedding(c["text"]) for c in all_chunks])
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, all_chunks


def save_index(index_dir: str | Path, index: faiss.IndexFlatL2, metadata: List[Dict[str, Any]]) -> None:
    d = Path(index_dir)
    d.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(d / "faiss.index"))
    with open(d / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)
    meta_json = [{k: v for k, v in m.items() if k != "text"} for m in metadata]
    (d / "metadata_manifest.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")


def load_index(index_dir: str | Path) -> Tuple[faiss.IndexFlatL2, List[Dict[str, Any]]]:
    d = Path(index_dir)
    index = faiss.read_index(str(d / "faiss.index"))
    with open(d / "metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    return index, metadata
