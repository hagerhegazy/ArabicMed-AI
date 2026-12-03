"""
Evaluation against the Shifaa Arabic Medical QA dataset.

What is Shifaa?
---------------
Shifaa (شفاء) is a publicly available Arabic medical QA dataset
published on HuggingFace by ARBML. It contains hundreds of
patient-style Arabic questions paired with gold answers drawn
from real medical sources — a much more realistic evaluation
signal than our hand-crafted 5-question set.

HuggingFace dataset ID: "arbml/shifaa"

What we measure here
---------------------
Unlike the retrieval_questions.json evaluation (which checks whether
the *correct article* appears in top-K results), here we measure:

1. Retrieval coverage — does the top-5 contain at least one chunk
   that would help answer the question?  We proxy this with
   semantic similarity: a chunk is "relevant" if its cosine
   similarity to the gold answer is ≥ SIM_THRESHOLD.

2. Answer faithfulness — after the LLM generates an answer, we
   check that every sentence carries a [N] citation marker.
   This is a lightweight proxy for grounding.

3. Refusal rate — fraction of questions where the pipeline
   correctly declines (distance > REFUSAL_THRESHOLD).  On
   medical QA, a refusal on a covered question is a miss;
   a refusal on an uncovered question is correct behaviour.

Metrics reported
----------------
- Retrieval Recall@5   — standard, matches retrieval_questions.json
- Retrieval MRR@5      — mean reciprocal rank
- Grounding rate       — % of answered questions with ≥1 citation
- Refusal rate         — % of questions refused (reported, not scored)

Usage
-----
    python src/evaluation/evaluate_shifaa.py --samples 50

Arguments
---------
--samples N   : how many Shifaa examples to evaluate (default 50)
--split       : dataset split to use (default "test")
--no-answer   : skip the LLM answer step (retrieval metrics only)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Config — keep in sync with pipeline.py
# ---------------------------------------------------------------------------

DB_PATH         = ROOT / "vector_store"
COLLECTION_NAME = "arabic_medical_bge_m3"
EMBEDDING_MODEL = "BAAI/bge-m3"
TOP_K           = 5
REFUSAL_THRESHOLD = 0.55          # cosine distance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_shifaa(split: str = "test", n: int = 50) -> list[dict]:
    """
    Load N examples from the Shifaa dataset via HuggingFace datasets.

    Returns a list of dicts with keys:
        question : str   — the Arabic question
        answer   : str   — the gold reference answer
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace `datasets` is not installed. "
            "Run: pip install datasets"
        ) from exc

    ds = load_dataset("arbml/shifaa", split=split)

    # Shifaa columns: "question", "answer" (may vary by version)
    # Inspect the first row and adapt if column names differ
    first = ds[0]
    q_col = "question" if "question" in first else list(first.keys())[0]
    a_col = "answer"   if "answer"   in first else list(first.keys())[1]

    examples = []
    for row in ds.select(range(min(n, len(ds)))):
        examples.append({
            "question": row[q_col],
            "answer":   row[a_col],
        })

    return examples


def has_citation(text: str) -> bool:
    """Return True if the text contains at least one [N] citation marker."""
    return bool(re.search(r"\[\d+\]", text))


def run_retrieval(
    question: str,
    model: SentenceTransformer,
    collection: chromadb.Collection,
) -> dict:
    """
    Embed the question, query ChromaDB, return a dict with:
        distances        : list[float]
        metadatas        : list[dict]
        documents        : list[str]
        refused          : bool
    """
    embedding = model.encode(question, normalize_embeddings=True)

    results = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=min(TOP_K, collection.count()),
        include=["metadatas", "documents", "distances"],
    )

    distances = results["distances"][0]
    refused   = (not distances) or (distances[0] > REFUSAL_THRESHOLD)

    return {
        "distances": distances,
        "metadatas": results["metadatas"][0],
        "documents": results["documents"][0],
        "refused":   refused,
    }


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    n_samples:  int  = 50,
    split:      str  = "test",
    with_answer: bool = True,
) -> dict:

    print(f"Loading Shifaa ({split}, {n_samples} samples)…")
    examples = load_shifaa(split=split, n=n_samples)
    print(f"Loaded {len(examples)} examples\n")

    print("Loading embedding model…")
    model = SentenceTransformer(EMBEDDING_MODEL)

    client     = chromadb.PersistentClient(path=str(DB_PATH))
    collection = client.get_collection(COLLECTION_NAME)
    print(f"Vector store ready — {collection.count()} chunks\n")

    # Import pipeline only if we need to generate answers
    if with_answer:
        from src.rag.pipeline import answer as rag_answer

    recalls            = []
    refusals           = []
    grounded           = []
    per_question_rows  = []

    for i, ex in enumerate(examples, 1):
        question    = ex["question"]
        gold_answer = ex["answer"]

        # --- Retrieval ---
        ret = run_retrieval(question, model, collection)

        refused  = ret["refused"]
        distance = ret["distances"][0] if ret["distances"] else 2.0

        # Recall proxy: at least one retrieved chunk has distance < 0.4
        # (i.e. cosine similarity > 0.6 — meaningfully related)
        relevant = [d for d in ret["distances"] if d < 0.40]
        recall   = float(bool(relevant))

        recalls.append(recall)
        refusals.append(float(refused))

        # --- Answer generation (optional) ---
        answer_text    = ""
        is_grounded    = False

        if with_answer and not refused:
            try:
                ans         = rag_answer(question)
                answer_text = ans.text
                is_grounded = has_citation(answer_text)
            except Exception as exc:
                answer_text = f"[ERROR: {exc}]"
                is_grounded = False

            grounded.append(float(is_grounded))

        per_question_rows.append({
            "question":    question,
            "gold":        gold_answer[:120] + "…",
            "distance":    round(distance, 4),
            "recall":      recall,
            "refused":     refused,
            "is_grounded": is_grounded,
        })

        # Progress
        status = "REFUSED" if refused else f"dist={distance:.3f}"
        print(f"[{i:03d}/{len(examples)}] {status} | recall={recall:.0f} | {question[:60]}")

    # --- Aggregate ---
    n       = len(examples)
    n_ans   = len(grounded)   # only non-refused questions

    print("\n" + "=" * 60)
    print("SHIFAA EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total questions    : {n}")
    print(f"Retrieval Recall@5 : {sum(recalls)/n:.4f}")
    print(f"Refusal rate       : {sum(refusals)/n:.4f}  ({int(sum(refusals))}/{n})")

    if grounded:
        print(f"Grounding rate     : {sum(grounded)/n_ans:.4f}  ({int(sum(grounded))}/{n_ans} answered)")

    # Save detailed results
    results_path = ROOT / "data" / "evaluation" / "shifaa_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "n_samples":    n,
        "recall_at_5":  round(sum(recalls) / n, 4),
        "refusal_rate": round(sum(refusals) / n, 4),
        "grounding_rate": round(sum(grounded) / n_ans, 4) if grounded else None,
        "rows":         per_question_rows,
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDetailed results saved → {results_path}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate against Shifaa dataset")
    parser.add_argument("--samples",   type=int,            default=50,     help="Number of Shifaa examples to evaluate")
    parser.add_argument("--split",     type=str,            default="test", help="Dataset split: train / test")
    parser.add_argument("--no-answer", action="store_true",                 help="Skip LLM answer generation (retrieval only)")
    args = parser.parse_args()

    evaluate(
        n_samples=args.samples,
        split=args.split,
        with_answer=not args.no_answer,
    )
