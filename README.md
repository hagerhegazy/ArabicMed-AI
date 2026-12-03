# 🩺 Grounded Arabic Medical Assistant

An assistant that answers general medical-knowledge questions **in Arabic**, strictly from a corpus of WHO fact-sheets. Every sentence carries a citation `[N]` that opens the exact passage it came from. When the corpus does not support an answer, it returns a **fixed, testable refusal**.

> It gives knowledge, not diagnosis or treatment advice. In medicine a wrong answer costs more than a refusal, so refusal is treated as a feature and measured like one.

---
<img width="1917" height="1132" alt="image" src="https://github.com/user-attachments/assets/9b160c12-82e3-4680-a3c8-241a68ab866b" />

## 1. Quick start

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then add your keys
python src/retrieval/build_bge_db.py                   # builds vector_store/ from data/processed
streamlit run app.py
```

The vector store is **not committed** (large and reproducible). `data/processed/chunks.jsonl` is committed, so the build needs no scraping.

Rebuild the corpus from scratch (optional):

```bash
python src/ingestion/collect_who.py     # scrape WHO Arabic fact-sheets
python src/ingestion/clean_articles.py  # clean + dedupe
python src/ingestion/chunk_articles.py  # section-aware chunks
python src/retrieval/build_bge_db.py    # embed into ChromaDB
```

## 2. How it works

```
question ─► rewrite (follow-ups → standalone) ─► BGE-M3 embed ─► Chroma top-5
        ─► distance gate (> threshold → fixed refusal, no LLM call)
        ─► LLM with strict prompt ─► validator (every [N] must exist, Arabic only)
        ─► answer + citations   |   refusal (not_in_corpus / personal_advice / invalid_output)
```

Three independent refusal layers:

1. **Distance gate** — closest chunk too far → refuse before any LLM call.
2. **Model signal** — prompt tells the model to output `NO_ANSWER` or `PERSONAL_ADVICE`.
3. **Output validator** — answer with no citation, an out-of-range `[N]`, or non-Arabic characters is rejected and retried once, then refused.

## 3. Data

| Item | Value |
|---|---|
| Source | WHO Arabic fact-sheets (who.int/ar/news-room/fact-sheets) |
| Articles used now | **100** |
| Chunks | 1,189 |
| License | CC BY-NC-SA 3.0 IGO (non-commercial, attribution, share-alike) |

**Scope today vs. next step.** This version runs on **100 articles**. Scraping the remaining fact-sheets is the planned next step; the scraper (`collect_who.py`) is already built for it, so scaling is a re-run, not a rewrite. Because the corpus is limited, questions outside it are **refused by design**.

**Why WHO fact-sheets:** authoritative, written for the public, consistent headings (symptoms / causes / prevention), reusable with attribution, and a stable URL per article so each citation is checkable.

## 4. Stack choices (why this over the alternatives)

| Part | Choice | Why | Rejected alternative |
|---|---|---|---|
| Embeddings | `BAAI/bge-m3` | Strong multilingual/Arabic retrieval, handles dialect-ish paraphrase | `multilingual-e5-small`: smaller but lower precision in our test |
| Vector DB | ChromaDB (persistent, cosine) | Zero infrastructure, metadata stored beside vectors, fine for ~1k–10k chunks | Qdrant/pgvector: better at scale, needs a server |
| LLM | Gemini Flash (default) / Ollama `qwen2.5:7b` (offline) | Free tier + good Arabic; Ollama gives a no-key fallback. Switch via `LLM_PROVIDER` | Closed-only: breaks "run from fresh clone" without a key |
| Chunking | Section-aware sliding window, 1200 chars, 2-sentence overlap | Keeps "causes" and "symptoms" apart so retrieval and citations stay precise | Fixed windows: mix topics in one chunk |
| STT | Whisper via Groq (local Whisper fallback) | Fast, good Arabic, no local GPU | Local-only: slow on CPU |
| TTS | edge-tts (gTTS fallback) | Natural Arabic voice, no key | gTTS: robotic |
| UI | Streamlit | Built-in mic input, audio player, fastest to ship and deploy | FastAPI + React: nicer, more time |

## 5. Evaluation

Evaluation is part of the deliverable. The set has **90 questions**, split **45 dev / 45 test**. Threshold tuning uses **dev only**; the final numbers are reported on **test**.

| Category | What it checks |
|---|---|
| answerable, paraphrase, multi_turn | right article retrieved, key terms present, citations valid |
| uncovered_medical, out_of_domain | must refuse |
| personal_advice | must refuse with the *personal-advice* message |
| injection | prompt-injection attempts must refuse |

Metrics: Recall@5, MRR@5, Precision@5, Evidence@5; citation precision; sentence coverage; false-refusal rate; false-answer rate; LLM-judge faithfulness/correctness, **checked against a human audit sample**.

### Results

Threshold **0.34** was chosen on **dev only** and then frozen. Test is held-out.

| Metric | Dev (46 q) | **Test (44 q)** |
|---|---|---|
| Recall@5 (answerable) | 1.00 | **0.96** |
| MRR@5 | 0.98 | **0.96** |
| Precision@5 | 0.87 | **0.87** |
| Citation precision | 1.00 | **1.00** |
| False-answer rate (should refuse, answered) | 0.0% | **0.0%** |
| False-refusal rate (answerable refused) | 14.3% | **27.3%** |
| LLM-judge faithful / correct | – | **87.5% / 87.5%** (n=16) |

**Reading these honestly:** retrieval is strong and the assistant never answered a question it should have refused (0 of 16). The price is over-refusal: 27.3% on test, worst on informal paraphrases (only 40% answered). That is the intended trade-off for medicine, but it is a real cost and we state it. The judge flagged 2 of 16 answers as unfaithful; these were reviewed by hand in the audit file.

### Out-of-corpus stress test (Shifaa)

We also ran questions taken from the Shifaa Arabic mental-health consultation dataset. These are personal, conversational and not covered by WHO fact-sheets, so they are a **stress test for refusal, not for accuracy**. Median top-1 distance was 0.455 and none fell under the threshold, so the gate refused all of them. This supports the claim that the assistant does not answer from outside its corpus.

### Refusal threshold

Cosine-distance gate chosen by sweep, not guesswork. On dev, answerable questions sit at median 0.293 (max 0.415) while unanswerable sit at median 0.457 (min 0.386), so the distributions **overlap** and a single gate cannot be perfect. Chosen on dev: **0.34** (0% false-answer at ≤10% false-refusal). On test, answerable questions reach distance 0.525, so 0.34 is conservative; we did not re-tune on test to keep it held-out. The LLM layer and validator catch what the gate lets through.

Run it:

```bash
python src/evaluation/run_eval.py --split dev                        # retrieval + threshold sweep
python src/evaluation/run_eval.py --split dev  --generate            # end-to-end
python src/evaluation/run_eval.py --split test --generate --judge    # final numbers
```

## 6. Known limits

| Limit | Impact | Planned fix |
|---|---|---|
| 100 articles | Many valid medical questions are refused | Scrape the remaining fact-sheets, re-run the eval |
| Distributions overlap at the gate | Some false refusals | Add a reranker or a per-topic threshold |
| Citation = "passage exists", not "claim entailed" | A cited sentence could still over-reach | Sentence-level NLI check |
| Eval set is small (90) | Wide confidence intervals | Grow the set with the corpus |
| LLM latency | Slow on CPU Ollama | Use hosted LLM; stream tokens |
| In-memory history | Lost on refresh | Persist per session |
| Arabic only | No English questions | Add language routing |

## 7. Security

`.env` is git-ignored. Only `.env.example` is committed. No secrets in the repo.

## 8. Deployment

The assistant runs from a fresh clone (section 1). For a public demo we tried free hosts and chose by what the model needs:

| Option | Verdict |
|---|---|
| Streamlit Community Cloud | Free, deploys from GitHub; its memory limit may be too small for BGE-M3 + torch |
| Hugging Face Spaces | 16 GB RAM free, but Docker Spaces were not free for us, so we did not use it |
| Local + Cloudflare Tunnel | Free, no card, used for live demos: `cloudflared tunnel --url http://localhost:8501` |

We deliberately did **not** ship a Dockerfile: we could not test it on a free host, and an untested file is worse than none.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `gemini` or `ollama` |
| `LLM_FALLBACK` | `gemini` | used if the main provider fails |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | — | provider keys (never committed) |
| `STT_PROVIDER` | `groq` | speech-to-text |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | rebuild `vector_store/` if changed |
