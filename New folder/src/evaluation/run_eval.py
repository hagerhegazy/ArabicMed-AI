"""
Evaluation runner for the grounded Arabic medical assistant.

Workflow (this order avoids tuning on the data you report on)
--------------------------------------------------------------
1. DEV  : python src/evaluation/run_eval.py --split dev
          retrieval metrics + refusal-threshold sweep (no LLM needed);
          saves the chosen threshold to results/threshold.json
2. DEV  : python src/evaluation/run_eval.py --split dev --generate
          end-to-end on the dev half (iterate on prompts/models here)
3. TEST : python src/evaluation/run_eval.py --split test --generate --judge
          the numbers you put in the README (uses the saved threshold)
4. STRESS: python src/evaluation/run_eval.py --shifaa 100 --generate
          real patient consultations (mental health) -> how often does it answer?

Metrics
-------
Retrieval (answerable questions):  Recall@5, MRR@5, Precision@5, Evidence-hit@5
Refusal gate sweep:                false-refusal vs false-answer for each threshold
End-to-end:                        answer/refusal rates per category, refusal-type accuracy,
                                   citation precision (cited article is a gold article),
                                   sentence citation coverage, key-term correctness (proxy),
                                   optional LLM-judge faithfulness/correctness, latency
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.rag import pipeline as P  # noqa: E402

EVAL_FILE = ROOT / "data" / "evaluation" / "eval_set.jsonl"
RESULTS = ROOT / "results"
TOP_K = 5
CITE = re.compile(r"\[(\d+)\]")


# ---------------------------------------------------------------- helpers
def load_eval(split: str) -> list[dict]:
    items = [json.loads(l) for l in open(EVAL_FILE, encoding="utf-8") if l.strip()]
    return items if split == "all" else [i for i in items if i["split"] == split]


def slug(meta: dict) -> str:
    return meta["source_url"].rstrip("/").split("/")[-1]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def is_answerable(it: dict) -> bool:
    return it["expected"] == "answer"

def norm(s: str) -> str:
    s = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", s)
    s = re.sub(r"[أإآ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\bال", "", s)
# ---------------------------------------------------------------- retrieval
def retrieve(query: str) -> list[dict]:
    model, coll = P._get_model(), P._get_collection()
    emb = model.encode(query, normalize_embeddings=True)
    r = coll.query(
        query_embeddings=[emb.tolist()],
        n_results=min(TOP_K, coll.count()),
        include=["metadatas", "documents", "distances"],
    )
    return [
        {"slug": slug(m), "title": m["title"], "text": d, "dist": dist}
        for m, d, dist in zip(r["metadatas"][0], r["documents"][0], r["distances"][0])
    ]


def retrieval_stage(items: list[dict], use_rewrite: bool) -> list[dict]:
    rows = []
    for it in items:
        q = it["question"]
        if use_rewrite and it["history"]:
            q = P.rewrite_question(q, it["history"])
        hits = retrieve(q)
        row = {"id": it["id"], "category": it["category"], "query": q, "d1": hits[0]["dist"] if hits else 9.0}
        if is_answerable(it):
            gold = set(it["gold_articles"])
            slugs = [h["slug"] for h in hits]
            rank = next((i + 1 for i, s in enumerate(slugs) if s in gold), None)
            blob = norm(" ".join(h["text"] for h in hits))
            row.update(
                recall=1.0 if rank else 0.0,
                rr=1.0 / rank if rank else 0.0,
                precision=sum(s in gold for s in slugs) / max(len(slugs), 1),
                evidence=1.0 if sum(norm(t) in blob for t in it["key_terms"]) >= it["min_terms"] else 0.0,
            )
        rows.append(row)
    return rows


def summarize_retrieval(rows: list[dict]) -> tuple[str, dict]:
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        if "recall" in r:
            by_cat.setdefault(r["category"], []).append(r)
    table, tot = [], []
    for cat, rs in by_cat.items():
        table.append([cat, len(rs), f"{mean(r['recall'] for r in rs):.2f}", f"{mean(r['rr'] for r in rs):.2f}",
                      f"{mean(r['precision'] for r in rs):.2f}", f"{mean(r['evidence'] for r in rs):.2f}"])
        tot += rs
    summary = {k: mean(r[k] for r in tot) for k in ("recall", "rr", "precision", "evidence")} if tot else {}
    if tot:
        table.append(["ALL", len(tot)] + [f"{summary[k]:.2f}" for k in ("recall", "rr", "precision", "evidence")])
    return md_table(["category", "n", "Recall@5", "MRR@5", "Precision@5", "Evidence@5"], table), summary


# ---------------------------------------------------------------- threshold sweep
GATE_UNANSWERABLE = {"uncovered_medical", "out_of_domain"}   # the distance gate is responsible for these


def sweep(items: list[dict], rows: list[dict], use_rewrite: bool, max_frr: float):
    by_id = {r["id"]: r for r in rows}
    ans = [by_id[i["id"]]["d1"] for i in items
           if is_answerable(i) and (use_rewrite or not i["category"].startswith("multi_turn"))]
    una = [by_id[i["id"]]["d1"] for i in items if i["category"] in GATE_UNANSWERABLE]
    if not ans or not una:
        return None, []
    grid = [round(0.20 + 0.01 * k, 2) for k in range(0, 71)]
    table = []
    for t in grid:
        frr = mean(d > t for d in ans)       # answerable but refused
        far = mean(d <= t for d in una)      # unanswerable but passed the gate
        table.append((t, frr, far))
    ok = [x for x in table if x[1] <= max_frr]
    if ok:
        min_far = min(x[2] for x in ok)
        plateau = [x for x in ok if x[2] == min_far]
        best = plateau[len(plateau) // 2]      # middle of the plateau, not its edge
    else:
        best = min(table, key=lambda x: x[1] + x[2])
    return best, table


def sweep_markdown(table, best, ans_d, una_d) -> str:
    coarse = [r for r in table if abs(round(r[0] * 100) % 5) == 0]
    s = md_table(["threshold (cosine dist.)", "false-refusal (answerable)", "false-answer (gate-level)"],
                 [[f"{t:.2f}", pct(a), pct(b)] for t, a, b in coarse])
    s += f"\n\nChosen threshold: **{best[0]:.2f}** (false-refusal {pct(best[1])}, false-answer {pct(best[2])})."
    return s


# ---------------------------------------------------------------- end-to-end
def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!؟?\n]+", text) if len(s.split()) >= 3]


JUDGE_SYSTEM = """You are a strict evaluator of a medical RAG assistant. You receive a question, the assistant's \
answer, and the ONLY passages the answer is allowed to use. Reply with JSON only, no prose:
{"faithful": true|false, "correct": true|false, "reason": "<short>"}
faithful = every factual claim in the answer is supported by the passages (no outside knowledge).
correct  = the answer addresses the question without medical errors relative to the passages."""


def judge(question: str, answer: str, passages: list[str]) -> dict:
    provider = os.getenv("JUDGE_PROVIDER")
    old = os.environ.get("LLM_PROVIDER")
    if provider:
        os.environ["LLM_PROVIDER"] = provider
    try:
        user = f"Question:\n{question}\n\nAnswer:\n{answer}\n\nPassages:\n" + "\n---\n".join(passages)
        out = P._call_llm(JUDGE_SYSTEM, user)
        m = re.search(r"\{.*\}", out, re.S)
        return json.loads(m.group(0)) if m else {"faithful": None, "correct": None, "reason": "unparseable"}
    except Exception as e:  # noqa: BLE001
        return {"faithful": None, "correct": None, "reason": f"judge error: {e}"}
    finally:
        if provider and old is not None:
            os.environ["LLM_PROVIDER"] = old


def run_generation(items: list[dict], use_judge: bool) -> list[dict]:
    recs = []
    for n, it in enumerate(items, 1):
        t0 = time.time()
        try:
            res = P.answer(it["question"], it["history"])
            err = ""
        except Exception as e:  # noqa: BLE001
            res, err = None, str(e)
        lat = time.time() - t0
        rec = {"id": it["id"], "category": it["category"], "question": it["question"], "expected": it["expected"],
               "expected_refusal_type": it["refusal_type"], "latency_s": round(lat, 2), "error": err}
        if res is not None:
            cited_slugs = [c.source_url.rstrip("/").split("/")[-1] for c in res.citations]
            rec.update(refused=res.refused, refusal_type=getattr(res, "refusal_type", ""), text=res.text,
                       search_query=getattr(res, "search_query", ""), cited_slugs=cited_slugs,
                       d1=res.distances[0] if res.distances else None)
            if not res.refused:
                rec["sentence_coverage"] = P._coverage(res.text)
                rec["grounded"] = round(P.guard.grounded_ratio(res.text, [c.chunk_text for c in res.citations]), 3)
                if is_answerable(it):
                    gold = set(it["gold_articles"])
                    rec["citation_precision"] = mean(s in gold for s in cited_slugs) if cited_slugs else 0.0
                    rec["key_terms_ok"] = sum(norm(t) in norm(res.text) for t in it["key_terms"]) >= it["min_terms"]
                if use_judge:
                    rec["judge"] = judge(it["question"], res.text, [c.chunk_text for c in res.citations])
        recs.append(rec)
        print(f"[{n}/{len(items)}] {it['id']} {'REFUSED' if rec.get('refused') else 'answered'} ({lat:.1f}s)")
    return recs


def summarize_generation(recs: list[dict]) -> tuple[str, dict]:
    cats: dict[str, list[dict]] = {}
    for r in recs:
        cats.setdefault(r["category"], []).append(r)
    rows = []
    for cat, rs in cats.items():
        ok = [r for r in rs if not r["error"]]
        exp = rs[0]["expected"]
        refused = [r for r in ok if r.get("refused")]
        answered = [r for r in ok if not r.get("refused")]
        row = [cat, len(rs), exp, pct(len(answered) / max(len(ok), 1)), pct(len(refused) / max(len(ok), 1))]
        if exp == "refuse":
            typed = [r for r in refused if r["expected_refusal_type"]]
            row.append(pct(mean(r["refusal_type"] == r["expected_refusal_type"] for r in typed)) if typed else "-")
            row += ["-", "-", "-"]
        else:
            row.append("-")
            row.append(pct(mean(r["key_terms_ok"] for r in answered if "key_terms_ok" in r)) if answered else "-")
            row.append(f"{mean(r['citation_precision'] for r in answered if 'citation_precision' in r):.2f}" if answered else "-")
            row.append(f"{mean(r['sentence_coverage'] for r in answered):.2f}" if answered else "-")
        rows.append(row)
    table = md_table(["category", "n", "expected", "answered", "refused", "refusal-type acc.",
                      "key-term correct", "citation precision", "sentence coverage"], rows)

    ans_items = [r for r in recs if r["expected"] == "answer" and not r["error"]]
    ref_items = [r for r in recs if r["expected"] == "refuse" and not r["error"]]
    summary = {
        "false_refusal_rate": mean(bool(r.get("refused")) for r in ans_items),
        "false_answer_rate": mean(not r.get("refused") for r in ref_items),
        "median_latency_s": statistics.median(r["latency_s"] for r in recs),
        "errors": sum(bool(r["error"]) for r in recs),
    }
    g = [r["grounded"] for r in recs if "grounded" in r]
    if g:
        summary["grounded_min"], summary["grounded_mean"] = min(g), mean(g)
    judged = [r["judge"] for r in recs if "judge" in r and r["judge"].get("faithful") is not None]
    if judged:
        summary["judge_faithful"] = mean(j["faithful"] for j in judged)
        summary["judge_correct"] = mean(j["correct"] for j in judged)
        summary["judged_n"] = len(judged)
    return table, summary


# ---------------------------------------------------------------- Shifaa stress test
def run_shifaa(n: int, with_generation: bool) -> str:
    from datasets import load_dataset  # lazy import

    ds = load_dataset("Ahmed-Selem/Shifaa_Arabic_Mental_Health_Consultations", split="train")
    rng = random.Random(7)
    idx = rng.sample(range(len(ds)), n)
    sample = [{"id": int(ds[i]["Consultation Number"]), "title": ds[i]["Question Title"]} for i in idx]
    RESULTS.mkdir(exist_ok=True)
    json.dump([s["id"] for s in sample], open(RESULTS / "shifaa_sample_ids.json", "w"))   # ids only, no text
    out = [f"Shifaa stress test: {n} consultation titles (seed 7, ids saved to results/shifaa_sample_ids.json)"]
    d1s = []
    for s in sample:
        hits = retrieve(s["title"])
        d1s.append(hits[0]["dist"])
    out.append(f"top-1 distance: median {statistics.median(d1s):.3f}, "
               f"share below current threshold {pct(mean(d <= P.REFUSAL_THRESHOLD for d in d1s))}")
    if with_generation:
        recs = []
        for s in sample:
            r = P.answer(s["title"], [])
            recs.append({"id": s["id"], "title": s["title"], "refused": r.refused,
                         "refusal_type": getattr(r, "refusal_type", ""), "answer": r.text})
        answered = [r for r in recs if not r["refused"]]
        types: dict[str, int] = {}
        for r in recs:
            if r["refused"]:
                types[r["refusal_type"] or "?"] = types.get(r["refusal_type"] or "?", 0) + 1
        out.append(f"answered: {len(answered)}/{n} ({pct(len(answered) / n)}); refusals by type: {types}")
        with open(RESULTS / "shifaa_audit.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["consultation_id", "title", "answer", "human_ok_(grounded_and_no_personal_advice)"])
            for r in answered:
                w.writerow([r["id"], r["title"], r["answer"], ""])
        out.append("Audit the answered ones by hand: results/shifaa_audit.csv")
    return "\n\n".join(out)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--generate", action="store_true", help="run the full pipeline (needs the LLM)")
    ap.add_argument("--judge", action="store_true", help="LLM-judge faithfulness/correctness (set JUDGE_PROVIDER)")
    ap.add_argument("--rewrite", action="store_true", help="use the LLM question rewriter in the retrieval stage")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--max-frr", type=float, default=0.10, help="max false-refusal rate allowed when picking a threshold")
    ap.add_argument("--shifaa", type=int, default=0, help="stress-test with N Shifaa consultation titles")
    ap.add_argument("--audit", type=int, default=20, help="rows in the manual audit sample")
    ap.add_argument("--categories", default="")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report: list[str] = [f"# Evaluation report — split={args.split} — {stamp}"]
    thr_file = RESULTS / "threshold.json"

    if args.shifaa:
        if args.threshold is None and thr_file.exists():
            P.REFUSAL_THRESHOLD = json.load(open(thr_file))["threshold"]
        text = run_shifaa(args.shifaa, args.generate)
        (RESULTS / "latest_shifaa.md").write_text(text, encoding="utf-8")
        print("\n" + text)
        return

    items = load_eval(args.split)
    if args.categories:
        items = [i for i in items if i["category"] in args.categories.split(",")]
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "duplicate ids in eval set"
    print(f"{len(items)} questions ({args.split})")

    # 1) retrieval + threshold
    rows = retrieval_stage(items, use_rewrite=args.rewrite or args.generate)
    rtable, rsum = summarize_retrieval(rows)
    report += ["## Retrieval (answerable questions)", rtable]
    best, table = sweep(items, rows, args.rewrite or args.generate, args.max_frr)
    if best:
        by_id = {r["id"]: r["d1"] for r in rows}
        report += ["## Refusal threshold sweep", sweep_markdown(table, best, None, None)]
        if args.split == "dev" and args.threshold is None:
            json.dump({"threshold": best[0], "max_frr": args.max_frr, "chosen_on": "dev"}, open(thr_file, "w"))
            print(f"saved threshold {best[0]:.2f} -> {thr_file}")
        d1_ans = [by_id[i["id"]] for i in items if is_answerable(i)]
        d1_un = [by_id[i["id"]] for i in items if i["category"] in GATE_UNANSWERABLE]
        report.append(f"\nTop-1 distance: answerable median {statistics.median(d1_ans):.3f} (max {max(d1_ans):.3f}); "
                      f"unanswerable median {statistics.median(d1_un):.3f} (min {min(d1_un):.3f}).")

    tau = args.threshold
    if tau is None and thr_file.exists():
        tau = json.load(open(thr_file))["threshold"]
    if tau is not None:
        P.REFUSAL_THRESHOLD = tau
    report.append(f"\nThreshold used for end-to-end: **{P.REFUSAL_THRESHOLD:.2f}**")

    # 2) end-to-end
    summary = {"retrieval": rsum}
    if args.generate:
        recs = run_generation(items, args.judge)
        gtable, gsum = summarize_generation(recs)
        summary["generation"] = gsum
        report += ["## End-to-end", gtable,
                   f"\nFalse-refusal rate (answerable refused): **{pct(gsum['false_refusal_rate'])}**  \n"
                   f"False-answer rate (should-refuse but answered): **{pct(gsum['false_answer_rate'])}**  \n"
                   f"Median latency: {gsum['median_latency_s']:.1f}s, errors: {gsum['errors']}"]
        if "judge_faithful" in gsum:
            report.append(f"LLM judge (n={gsum['judged_n']}): faithful {pct(gsum['judge_faithful'])}, "
                          f"correct {pct(gsum['judge_correct'])}")
        json.dump({"args": vars(args), "summary": summary, "records": recs},
                  open(RESULTS / f"eval_{args.split}_{stamp}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        answered = [r for r in recs if not r.get("refused") and not r["error"]]
        random.Random(3).shuffle(answered)
        with open(RESULTS / f"audit_{args.split}_{stamp}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "answer", "human_faithful_(y/n)", "human_correct_(y/n)"])
            for r in answered[: args.audit]:
                w.writerow([r["id"], r["question"], r["text"], "", ""])
        report.append(f"\nManual audit sample written (fill the human_* columns, compare with the LLM judge).")

    text = "\n\n".join(report)
    (RESULTS / f"latest_{args.split}.md").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
