"""Load markdown filings from event-centric folders (e.g. Event_01/)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from src.document import DocumentObject

_EVENT_DIR = re.compile(r"^Event_\d+$", re.IGNORECASE)


def load_documents(base_path: str | Path) -> List[DocumentObject]:
    """
    Walk immediate subdirectories of base_path whose names match Event_*.
    Each .md file becomes a DocumentObject with event_id = folder name.
    """
    root = Path(base_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root not found: {root}")

    docs: List[DocumentObject] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if not _EVENT_DIR.match(folder.name):
            continue
        event_id = folder.name
        for path in sorted(folder.glob("*.md")):
            text = path.read_text(encoding="utf-8", errors="replace")
            docs.append(
                DocumentObject(
                    path=path,
                    event_id=event_id,
                    filename=path.name,
                    text=text,
                )
            )
    return docs
