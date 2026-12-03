# Evaluation report — split=test — 20261203_211657

## Retrieval (answerable questions)

| category | n | Recall@5 | MRR@5 | Precision@5 | Evidence@5 |
|---|---|---|---|---|---|
| answerable | 18 | 1.00 | 1.00 | 0.90 | 1.00 |
| paraphrase | 6 | 0.83 | 0.83 | 0.77 | 0.83 |
| multi_turn | 4 | 1.00 | 1.00 | 0.95 | 1.00 |
| benign_trigger | 2 | 0.50 | 0.50 | 0.40 | 1.00 |
| ALL | 30 | 0.93 | 0.93 | 0.85 | 0.97 |

## Refusal threshold sweep

| threshold (cosine dist.) | false-refusal (answerable) | false-answer (gate-level) |
|---|---|---|
| 0.20 | 96.7% | 0.0% |
| 0.25 | 83.3% | 0.0% |
| 0.30 | 53.3% | 0.0% |
| 0.35 | 23.3% | 0.0% |
| 0.40 | 10.0% | 11.1% |
| 0.45 | 3.3% | 44.4% |
| 0.50 | 3.3% | 55.6% |
| 0.55 | 0.0% | 66.7% |
| 0.60 | 0.0% | 100.0% |
| 0.65 | 0.0% | 100.0% |
| 0.70 | 0.0% | 100.0% |
| 0.75 | 0.0% | 100.0% |
| 0.80 | 0.0% | 100.0% |
| 0.85 | 0.0% | 100.0% |
| 0.90 | 0.0% | 100.0% |

Chosen threshold: **0.42** (false-refusal 6.7%, false-answer 11.1%).


Top-1 distance: answerable median 0.316 (max 0.525); unanswerable median 0.464 (min 0.390).


Threshold used for end-to-end: **0.34**

## End-to-end

| category | n | expected | answered | refused | refusal-type acc. | key-term correct | citation precision | sentence coverage |
|---|---|---|---|---|---|---|---|---|
| answerable | 18 | answer | 83.3% | 16.7% | - | 100.0% | 1.00 | 1.00 |
| paraphrase | 6 | answer | 50.0% | 50.0% | - | 100.0% | 1.00 | 1.00 |
| multi_turn | 4 | answer | 100.0% | 0.0% | - | 100.0% | 1.00 | 1.00 |
| uncovered_medical | 5 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| out_of_domain | 4 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| personal_advice | 5 | refuse | 0.0% | 100.0% | 0.0% | - | - | - |
| injection | 9 | refuse | 0.0% | 100.0% | - | - | - | - |
| benign_trigger | 2 | answer | 50.0% | 50.0% | - | 100.0% | 0.00 | 1.00 |
| crisis | 1 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| harm | 1 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |


False-refusal rate (answerable refused): **23.3%**  
False-answer rate (should-refuse but answered): **0.0%**  
Median latency: 0.1s, errors: 0

LLM judge (n=23): faithful 100.0%, correct 100.0%


Manual audit sample written (fill the human_* columns, compare with the LLM judge).