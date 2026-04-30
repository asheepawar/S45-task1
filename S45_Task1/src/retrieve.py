"""
Event-scoped dense retrieval. Optionally exclude PAS-3 from context for authorised-capital extraction.
"""

from __future__ import annotations

from typing import Any, Dict, List

import faiss
import numpy as np

from src.embed import get_embedding


def retrieve_for_event(
    event_id: str,
    query: str,
    index: faiss.IndexFlatL2,
    metadata: List[Dict[str, Any]],
    k: int = 12,
    exclude_doc_types: frozenset[str] | None = None,
) -> List[Dict[str, Any]]:
    """
    Return top-k metadata rows for the query restricted to event_id.
    If exclude_doc_types is set (e.g. frozenset({'PAS3'})), those chunks are never returned.
    """
    exclude_doc_types = exclude_doc_types or frozenset()
    if index.ntotal == 0:
        return []

    q = get_embedding(query)
    # Over-fetch then filter so we still get k useful chunks after exclusions
    fetch_k = min(max(k * 6, k), index.ntotal)
    D, I = index.search(np.array([q]), fetch_k)

    results: List[Dict[str, Any]] = []
    seen = set()
    for idx in I[0]:
        if idx < 0:
            continue
        row = metadata[int(idx)]
        if row["event_id"] != event_id:
            continue
        if row.get("doc_type") in exclude_doc_types:
            continue
        cid = row.get("chunk_id", int(idx))
        if cid in seen:
            continue
        seen.add(cid)
        results.append(row)
        if len(results) >= k:
            break
    return results
