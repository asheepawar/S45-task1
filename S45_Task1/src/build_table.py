"""
Aggregate per-event extraction dicts into a DRHP-style "History of Authorised Share Capital" CSV.
Columns align with DRHP layout: Date | From | To | AGM/EGM | traceability.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd


def _rupee_hint(text: str) -> str:
    """Prefer ₹ and Indian-style presentation when digits are present."""
    t = (text or "").strip()
    if not t or "FLAG" in t.upper():
        return t
    if "₹" not in t and "rs" not in t.lower() and re.search(r"\d", t):
        return f"₹ {t.lstrip('₹').strip()}"
    return t


def build_table(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Columns (DRHP-style):
    - Date of Shareholder's Meeting
    - Particulars From
    - Particulars To
    - AGM/EGM
    - Source_Traceability
    """
    out_rows: List[Dict[str, Any]] = []

    for r in rows:
        date_s = str(r.get("date_of_shareholders_resolution", "FLAG: UNCONFIRMED")).strip()
        p_from = _rupee_hint(str(r.get("particulars_from", "")))
        p_to = _rupee_hint(str(r.get("particulars_to", "")))
        srn = str(r.get("srn_number", "FLAG: UNCONFIRMED")).strip()
        meeting = str(r.get("agm_or_egm", "FLAG: UNCONFIRMED")).strip()

        trace_parts = [f"event={r.get('event_id', '')}"]
        if srn and "FLAG" not in srn.upper():
            trace_parts.append(f"SRN={srn}")
        src_files = r.get("source_files_used") or r.get("retrieved_chunk_files") or []
        if isinstance(src_files, list):
            trace_parts.append("files=" + ";".join(str(x) for x in src_files))
        if r.get("_date_source"):
            trace_parts.append(f"date_source={r['_date_source']}")

        out_rows.append(
            {
                "Date of Shareholder's Meeting": date_s,
                "Particulars From": p_from if p_from else "-",
                "Particulars To": p_to if p_to else "FLAG: UNCONFIRMED",
                "AGM/EGM": meeting,
                "Source_Traceability": " | ".join(trace_parts),
            }
        )

    return pd.DataFrame(out_rows)
