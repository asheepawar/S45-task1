"""Group classified documents by event_id."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from src.document import DocumentObject


def _event_sort_key(event_id: str) -> tuple:
    m = re.search(r"(\d+)$", event_id)
    n = int(m.group(1)) if m else 0
    return (event_id.lower(), n)


def group_events(docs: List[DocumentObject]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[DocumentObject]] = {}
    for doc in docs:
        buckets.setdefault(doc.event_id, []).append(doc)
    out = []
    for eid in sorted(buckets.keys(), key=_event_sort_key):
        out.append({"event_id": eid, "docs": buckets[eid]})
    return out
