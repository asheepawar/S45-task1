#!/usr/bin/env python3
"""
Verify drhp_capital_structure.csv against data/ground_truth.json.
Exit 0 if all checks pass; non-zero on mismatch.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(ROOT / "drhp_capital_structure.csv"))
    p.add_argument("--truth", default=str(ROOT / "data" / "ground_truth.json"))
    args = p.parse_args()

    csv_path = Path(args.csv)
    truth_path = Path(args.truth)
    if not csv_path.is_file():
        print(f"Missing CSV: {csv_path}", file=sys.stderr)
        return 2
    if not truth_path.is_file():
        print(f"Missing ground truth: {truth_path}", file=sys.stderr)
        return 2

    df = pd.read_csv(csv_path)
    with open(truth_path, encoding="utf-8") as f:
        truth = json.load(f)

    expected = truth.get("rows", [])
    if len(df) != len(expected):
        print(
            f"Row count mismatch: csv={len(df)} truth={len(expected)}",
            file=sys.stderr,
        )
        return 1

    errors = []
    for i, exp in enumerate(expected):
        row = df.iloc[i]
        eid = exp.get("event_id")
        trace_raw = str(row.get("Source_Traceability", ""))
        trace_norm = _norm(trace_raw)
        # Compare case-insensitively: _norm() lowercases the CSV cell but eid is mixed-case (Event_01).
        if eid and _norm(eid) not in trace_norm:
            errors.append(f"Row {i}: expected event_id {eid} in Source_Traceability")

        if exp.get("srn_must_contain"):
            if exp["srn_must_contain"] not in trace_raw:
                errors.append(f"Row {i}: SRN {exp['srn_must_contain']} not in trace")

        date_cell = str(
            row.get(
                "Date of Shareholder's Meeting",
                row.get("Date of Shareholder's Resolution", ""),
            )
        )
        if exp.get("date_must_contain"):
            if exp["date_must_contain"] not in date_cell:
                errors.append(
                    f"Row {i}: date cell should contain {exp['date_must_contain']!r}, got {date_cell!r}"
                )

        if exp.get("date_must_be_unconfirmed"):
            if "FLAG: UNCONFIRMED" not in date_cell.upper():
                errors.append(
                    f"Row {i}: expected FLAG: UNCONFIRMED in date, got {date_cell!r}"
                )

        if exp.get("must_not_reference_pas3_in_trace"):
            tr = str(row.get("Source_Traceability", "")).lower()
            if "pas" in tr and "3" in tr:
                errors.append(f"Row {i}: trace should not highlight PAS-3 for capital row")

        if exp.get("agm_or_egm_must_contain"):
            mt = str(row.get("AGM/EGM", ""))
            if exp["agm_or_egm_must_contain"] not in mt:
                errors.append(
                    f"Row {i}: AGM/EGM column should contain {exp['agm_or_egm_must_contain']!r}, got {mt!r}"
                )

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        return 1

    print("All ground_truth checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
