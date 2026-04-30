"""
Rule-based document classification for Indian corporate markdown filings.
Assigns doc_type, official_status (SRN / filing cues), and preserves event_id from folder.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.document import DocumentObject

_SRN_LINE = re.compile(
    r"(?:eForm\s+)?(?:Service\s+request\s+number\s*\(SRN\)|SRN\s+of\s+Form)\s*[|:]?\s*([A-Z]\d{6,14})",
    re.IGNORECASE,
)
_DIGITAL_SIG_CUE = re.compile(
    r"(digitally signed|this e-form is hereby registered|taken on file)",
    re.IGNORECASE,
)


def _norm_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def classify_filename(filename: str) -> str | None:
    """Return doc_type from filename heuristics, or None if unknown."""
    n = _norm_name(filename)
    if "sh7" in n or "sh_7" in n or n == "sh7.md":
        return "SH7"
    if "pas" in n and "3" in filename.lower():
        return "PAS3"
    if "pas3" in n:
        return "PAS3"
    if "moa" in n:
        return "MOA"
    if "egm_resolution" in n or n.endswith("egm_resolution.md"):
        return "EGM_RESOLUTION"
    if "board" in n and "resolution" in n:
        return "BOARD_RESOLUTION"
    if "board_meeting" in n or "board meeting" in filename.lower():
        return "BOARD_RESOLUTION"
    if "notice" in n and "egm" in n:
        return "OTHER"
    if n == "egm.md":
        return "EGM_RESOLUTION"
    return None


def classify_from_content(text: str) -> str | None:
    t = text[:8000]
    if "FORM NO. SH-7" in t or "FORM NO.SH-7" in t.replace(" ", ""):
        return "SH7"
    if "FORM NO. PAS-3" in t or "PAS-3 Return of Allotment" in t:
        return "PAS3"
    if "MEMORANDUM OF ASSOCIATION" in t and "AUTHORISED SHARE CAPITAL" in t.upper():
        return "MOA"
    if "CERTIFIED TRUE COPY" in t and (
        "ORDINARY RESOLUTION" in t or "EXTRA ORDINARY GENERAL MEETING" in t.upper()
    ):
        if "ALLOTMENT" in t and "PAS" in t:
            return "BOARD_RESOLUTION"
        if "AUTHORISED SHARE CAPITAL" in t.upper() or "CLAUSE V" in t.upper():
            return "EGM_RESOLUTION"
    if "BOARD OF DIRECTORS" in t and "AUTHORISED SHARE CAPITAL" in t.upper():
        return "BOARD_RESOLUTION"
    return None


def detect_official_status(text: str) -> str:
    """OFFICIAL_FILING if SRN or strong ROC registration cues appear."""
    if _SRN_LINE.search(text):
        return "OFFICIAL_FILING"
    if _DIGITAL_SIG_CUE.search(text) and "SRN" in text.upper():
        return "OFFICIAL_FILING"
    if _DIGITAL_SIG_CUE.search(text) and re.search(r"\b[A-Z]\d{8,12}\b", text):
        return "OFFICIAL_FILING"
    return "UNOFFICIAL_DRAFT"


def classify_document(doc: DocumentObject) -> DocumentObject:
    """Mutates and returns the same DocumentObject with doc_type and official_status."""
    by_name = classify_filename(doc.filename)
    by_text = classify_from_content(doc.text) if by_name is None else None
    doc.doc_type = by_name or by_text or "OTHER"
    doc.official_status = detect_official_status(doc.text)
    return doc
