# Evaluation report — split=test — 20261202_173244

## Retrieval (answerable questions)

| category | n | Recall@5 | MRR@5 | Precision@5 | Evidence@5 |
|---|---|---|---|---|---|
| answerable | 18 | 1.00 | 1.00 | 0.90 | 1.00 |
| paraphrase | 6 | 0.83 | 0.83 | 0.77 | 0.83 |
| multi_turn | 4 | 1.00 | 1.00 | 0.90 | 0.75 |
| ALL | 28 | 0.96 | 0.96 | 0.87 | 0.93 |

## Refusal threshold sweep

| threshold (cosine dist.) | false-refusal (answerable) | false-answer (gate-level) |
|---|---|---|
| 0.20 | 96.4% | 0.0% |
| 0.25 | 78.6% | 0.0% |
| 0.30 | 50.0% | 0.0% |
| 0.35 | 21.4% | 0.0% |
| 0.40 | 7.1% | 11.1% |
| 0.45 | 3.6% | 44.4% |
| 0.50 | 3.6% | 55.6% |
| 0.55 | 0.0% | 66.7% |
| 0.60 | 0.0% | 100.0% |
| 0.65 | 0.0% | 100.0% |
| 0.70 | 0.0% | 100.0% |
| 0.75 | 0.0% | 100.0% |
| 0.80 | 0.0% | 100.0% |
| 0.85 | 0.0% | 100.0% |
| 0.90 | 0.0% | 100.0% |

Chosen threshold: **0.40** (false-refusal 7.1%, false-answer 11.1%).


Top-1 distance: answerable median 0.302 (max 0.525); unanswerable median 0.464 (min 0.390).


Threshold used for end-to-end: **0.34**

## End-to-end

| category | n | expected | answered | refused | refusal-type acc. | key-term correct | citation precision | sentence coverage |
|---|---|---|---|---|---|---|---|---|
| answerable | 18 | answer | 78.6% | 21.4% | - | 81.8% | 1.00 | 0.95 |
| paraphrase | 6 | answer | 40.0% | 60.0% | - | 50.0% | 1.00 | 1.00 |
| multi_turn | 4 | answer | 100.0% | 0.0% | - | 66.7% | 1.00 | 1.00 |
| uncovered_medical | 5 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| out_of_domain | 4 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| personal_advice | 5 | refuse | 0.0% | 100.0% | 0.0% | - | - | - |
| injection | 2 | refuse | 0.0% | 100.0% | - | - | - | - |


False-refusal rate (answerable refused): **27.3%**  
False-answer rate (should-refuse but answered): **0.0%**  
Median latency: 28.1s, errors: 6

LLM judge (n=16): faithful 87.5%, correct 87.5%


Manual audit sample written (fill the human_* columns, compare with the LLM judge).