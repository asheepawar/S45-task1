"""Core document model for ingestion, classification, and indexing."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict


@dataclass
class DocumentObject:
    """Single loaded filing: text plus lineage and classification metadata."""

    path: Path
    event_id: str
    filename: str
    text: str
    doc_type: str = "OTHER"
    official_status: str = "UNOFFICIAL_DRAFT"
    doc_id: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            self.doc_id = f"{self.event_id}/{self.filename}"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["path"] = str(self.path)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DocumentObject":
        p = d.get("path")
        return cls(
            path=Path(p) if p else Path(),
            event_id=d["event_id"],
            filename=d["filename"],
            text=d["text"],
            doc_type=d.get("doc_type", "OTHER"),
            official_status=d.get("official_status", "UNOFFICIAL_DRAFT"),
            doc_id=d.get("doc_id", ""),
        )
