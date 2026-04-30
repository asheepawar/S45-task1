#!/usr/bin/env python3
"""
DRHP Capital Structure pipeline: ingest → classify → chunk/embed (FAISS) →
event-scoped retrieval → Ollama extraction → CSV table.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python main.py` from project root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classify import classify_document
from src.embed import build_vector_db, save_index
from src.extract import extract_event
from src.group import group_events
from src.ingest import load_documents
from src.build_table import build_table


def main() -> int:
    parser = argparse.ArgumentParser(description="DRHP Authorised Share Capital extraction pipeline")
    parser.add_argument(
        "--data",
        type=str,
        default=str(ROOT / "Solaris_Tech_Dataset"),
        help="Root folder containing Event_* subdirectories",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "drhp_capital_structure.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=str(ROOT / "index"),
        help="Directory to persist FAISS index + metadata",
    )
    parser.add_argument(
        "--skip-index-save",
        action="store_true",
        help="Do not write index to disk (ephemeral run)",
    )
    args = parser.parse_args()

    data_root = Path(args.data).resolve()
    print(f"[1/5] Loading documents from {data_root} ...")
    docs = load_documents(data_root)
    if not docs:
        print("No Event_* markdown files found. Check --data path.", file=sys.stderr)
        return 1

    print(f"[2/5] Classifying {len(docs)} documents ...")
    for d in docs:
        classify_document(d)

    events = group_events(docs)
    print(f"      Grouped into {len(events)} events.")

    print("[3/5] Chunking + embedding + FAISS ...")
    index, meta = build_vector_db(events)
    print(f"      Index vectors: {index.ntotal}")

    if not args.skip_index_save:
        save_index(args.index_dir, index, meta)
        print(f"      Saved index to {args.index_dir}")

    print("[4/5] Per-event extraction (Ollama) ...")
    results = []
    for event in events:
        eid = event["event_id"]
        # Only events that include an SH-7 style capital filing
        if not any(getattr(d, "doc_type", None) == "SH7" for d in event["docs"]):
            print(f"      Skip {eid}: no SH7 document")
            continue
        print(f"      Extracting {eid} ...")
        row = extract_event(eid, event["docs"], index, meta)
        results.append(row)

    if not results:
        print("No extraction results.", file=sys.stderr)
        return 1

    print("[5/5] Building table ...")
    df = build_table(results)
    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
