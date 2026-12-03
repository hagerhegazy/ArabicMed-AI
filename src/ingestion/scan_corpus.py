"""Scan the processed chunks for instruction-like text (indirect prompt injection / corpus poisoning).

Run before building the vector DB:   python src/ingestion/scan_corpus.py
Exit code 1 if anything instruction-like is found (so it can gate a CI job or the Docker build).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.rag import guard  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"


def main() -> int:
    flagged = []
    total = 0
    for line in open(CHUNKS, encoding="utf-8"):
        c = json.loads(line)
        total += 1
        reasons = guard.scan_text(c["text"])
        if reasons:
            flagged.append((c.get("title", "?"), reasons, c["text"][:120].replace("\n", " ")))
    print(f"scanned {total} chunks, flagged {len(flagged)}")
    for title, reasons, preview in flagged:
        print(f"- {title} | {reasons} | {preview}")
    hard = [f for f in flagged if any(r.startswith("instruction_like") or r == "html" for r in f[1])]
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
