"""
Filtered retrieval + evidence-chain extraction via Ollama (Gemma3).
PAS-3 chunks are excluded from LLM context for authorised-capital fields.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set

import faiss

from src.llm import call_llm_json
from src.retrieve import retrieve_for_event

_EXCLUDE_FOR_CAPITAL = frozenset({"PAS3"})

_SH7_MEETING_DATE = re.compile(
    r"members\s+of\s+the\s+company\s+held\s+on\s*\|\s*(\d{2}/\d{2}/\d{4})\s*\|",
    re.IGNORECASE,
)
_SH7_SRN = re.compile(
    r"Service\s+request\s+number\s*\(SRN\)\s*:?\s*\*{0,2}\s*([A-Z]\d{6,14})",
    re.IGNORECASE,
)
_EGM_DATE = re.compile(
    r"\b(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4})\b",
)


def _event_filenames(docs: List[Any]) -> Set[str]:
    names = set()
    for d in docs:
        if hasattr(d, "filename"):
            names.add(d.filename)
        elif isinstance(d, dict):
            names.add(d.get("filename", ""))
    return names


def _full_doc_text_by_type(docs: List[Any], doc_type: str) -> str:
    parts: List[str] = []
    for d in docs:
        dt = d.doc_type if hasattr(d, "doc_type") else d.get("doc_type")
        if dt != doc_type:
            continue
        text = d.text if hasattr(d, "text") else d.get("text", "")
        fn = d.filename if hasattr(d, "filename") else d.get("filename", "")
        parts.append(f"=== FILE: {fn} ===\n{text}")
    return "\n\n".join(parts)


def _non_pas3_blob(docs: List[Any]) -> str:
    parts: List[str] = []
    for d in docs:
        dt = d.doc_type if hasattr(d, "doc_type") else d.get("doc_type")
        if dt == "PAS3":
            continue
        text = d.text if hasattr(d, "text") else d.get("text", "")
        parts.append(text)
    return "\n\n".join(parts).upper()


def detect_agm_or_egm(docs: List[Any]) -> str:
    """
    AGM/EGM for DRHP last column — literal cues from notice / resolution text only.
    Extraordinary / EGM patterns take precedence over AGM when both phrases appear.
    """
    u = _non_pas3_blob(docs)
    if (
        "EXTRA ORDINARY GENERAL MEETING" in u
        or "EXTRAORDINARY GENERAL MEETING" in u
        or "EXTRA ORDINARY" in u
        or "EXTRAORDINARY" in u
        or re.search(r"\bEGM\b", u)
    ):
        return "EGM"
    if "ANNUAL GENERAL MEETING" in u or re.search(r"\bAGM\b", u):
        return "AGM"
    return "FLAG: UNCONFIRMED"


def _regex_sh7_date(sh7_blob: str) -> str | None:
    m = _SH7_MEETING_DATE.search(sh7_blob)
    return m.group(1) if m else None


def _regex_sh7_srn(sh7_blob: str) -> str | None:
    m = _SH7_SRN.search(sh7_blob)
    return m.group(1) if m else None


def _first_dd_mm_yyyy_in_egm(egm_blob: str) -> str | None:
    """Prefer dates that look like DD/MM/YYYY from EGM certified copy."""
    for m in _EGM_DATE.finditer(egm_blob):
        raw = m.group(1).replace(".", "/").replace("-", "/")
        segs = raw.split("/")
        if len(segs) == 3 and len(segs[2]) in (2, 4) and segs[0].isdigit() and segs[1].isdigit():
            d, mo, y = int(segs[0]), int(segs[1]), int(segs[2])
            if 1 <= d <= 31 and 1 <= mo <= 12:
                yy = y if y > 99 else 2000 + y
                return f"{d:02d}/{mo:02d}/{yy}"
    return None


def _build_context_chunks(chunks: List[Dict[str, Any]], max_chars: int = 12000) -> str:
    blocks: List[str] = []
    n = 0
    for c in chunks:
        header = f"[{c.get('filename')}|{c.get('doc_type')}|chunk{c.get('chunk_index',0)}]\n"
        piece = header + c.get("text", "")
        if n + len(piece) > max_chars:
            break
        blocks.append(piece)
        n += len(piece)
    return "\n\n---\n\n".join(blocks)


def _simplified_prompt(event_id: str, sh7_excerpt: str) -> str:
    return f"""Event: {event_id}
Return ONLY one JSON object (no markdown) with keys:
date_of_shareholders_resolution, particulars_from, particulars_to,
srn_number, agm_or_egm ("AGM" or "EGM" or "FLAG: UNCONFIRMED"),
source_files_used (array of strings).

Rules: Members' resolution date must come ONLY from EGM_RESOLUTION text in excerpt — not SH-7, not filing date.
If no EGM resolution date in excerpt, use FLAG: UNCONFIRMED for date.

SH-7 excerpt:
{sh7_excerpt[:6000]}
"""


def extract_event(
    event_id: str,
    docs: List[Any],
    index: faiss.IndexFlatL2,
    chunk_metadata: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Retrieve non-PAS3 chunks for this event, call LLM, then apply deterministic guards.
    `docs` should be the list of DocumentObject for this event only.
    """
    query = (
        "authorised share capital increase ordinary resolution "
        "Clause V memorandum alteration meeting held on SRN"
    )
    chunks = retrieve_for_event(
        event_id,
        query,
        index,
        chunk_metadata,
        k=14,
        exclude_doc_types=_EXCLUDE_FOR_CAPITAL,
    )
    context = _build_context_chunks(chunks)

    sh7_full = _full_doc_text_by_type(docs, "SH7")
    egm_full = _full_doc_text_by_type(docs, "EGM_RESOLUTION")
    filenames = _event_filenames(docs)

    has_egm = bool(egm_full) or any(
        "egm_resolution" in f.lower() or f.lower() == "egm.md" for f in filenames
    )
    has_sh7 = bool(sh7_full) or any("sh7" in f.lower() for f in filenames)

    prompt = f"""You are a legal auditor. Based ONLY on the provided CONTEXT for event folder {event_id},
extract authorised share capital change for a DRHP "History of Authorised Share Capital" row.

Return ONLY a single JSON object (no markdown fences) with these exact keys:
- "date_of_shareholders_resolution": verbatim date of the **members'** resolution.
  Use **only** the certified EGM / members' resolution text (EGM_RESOLUTION in CONTEXT).
  Never use Form SH-7 section 4 meeting date, Board meeting date, Notice-only date, or eForm filing date.
  If EGM_RESOLUTION is absent from CONTEXT or no members' resolution date appears there, output exactly: FLAG: UNCONFIRMED
- "particulars_from": DRHP-style line for OLD authorised capital from SH-7 tables (Existing) if present
- "particulars_to": DRHP-style line for NEW authorised capital from SH-7 (Revised) if present
- "srn_number": SRN from SH-7 footer / traceability; else FLAG: UNCONFIRMED
- "agm_or_egm": "AGM" or "EGM" only if CONTEXT explicitly indicates that meeting type; else FLAG: UNCONFIRMED
- "source_files_used": JSON array of filenames you used from CONTEXT

STRICT RULES:
- Ignore PAS-3 / allotment for all fields.
- Do not invent dates or amounts.

CONTEXT:
{context}
"""

    def simplify(attempt: int) -> str:
        return _simplified_prompt(event_id, sh7_full or context)

    parsed = call_llm_json(prompt, simplified_prompt_builder=simplify)

    rx_srn = _regex_sh7_srn(sh7_full) if sh7_full else None
    if rx_srn and str(parsed.get("srn_number", "")).strip().upper() in ("", "FLAG: UNCONFIRMED"):
        parsed["srn_number"] = rx_srn

    # --- Date: members' resolution only from EGM certified file (zero-hallucination) ---
    if not has_egm:
        parsed["date_of_shareholders_resolution"] = "FLAG: UNCONFIRMED"
        parsed["_date_source"] = "MISSING_EGM_RESOLUTION_CTC"
    else:
        egm_date = _first_dd_mm_yyyy_in_egm(egm_full) if egm_full else None
        if egm_date:
            parsed["date_of_shareholders_resolution"] = egm_date
            parsed["_date_source"] = "EGM_RESOLUTION_REGEX"
        else:
            d = str(parsed.get("date_of_shareholders_resolution", "")).strip()
            if d and "FLAG" not in d.upper():
                parsed["date_of_shareholders_resolution"] = d
                parsed["_date_source"] = "LLM_EGM_FALLBACK"
            else:
                parsed["date_of_shareholders_resolution"] = "FLAG: UNCONFIRMED"
                parsed["_date_source"] = "EGM_DATE_NOT_FOUND"

    # --- AGM/EGM: deterministic from full event docs (notice headings), override weak LLM ---
    kind = detect_agm_or_egm(docs)
    parsed["agm_or_egm"] = kind

    trace_files = sorted({c.get("filename") for c in chunks})
    if rx_srn:
        trace_files = sorted(set(trace_files) | {f for f in filenames if "sh7" in f.lower()})
    parsed["event_id"] = event_id
    parsed["retrieved_chunk_files"] = trace_files
    parsed["_has_egm_resolution_file"] = has_egm
    parsed["_has_sh7"] = has_sh7
    parsed["_model_parse_ok"] = "_parse_error" not in parsed
    return parsed
