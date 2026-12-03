# Evaluation report — split=dev — 20261202_194208

## Retrieval (answerable questions)

| category | n | Recall@5 | MRR@5 | Precision@5 | Evidence@5 |
|---|---|---|---|---|---|
| answerable | 18 | 1.00 | 1.00 | 0.86 | 0.94 |
| paraphrase | 6 | 1.00 | 0.89 | 0.83 | 1.00 |
| multi_turn | 5 | 1.00 | 1.00 | 1.00 | 1.00 |
| multi_turn_topic_switch | 1 | 1.00 | 1.00 | 1.00 | 1.00 |
| ALL | 30 | 1.00 | 0.98 | 0.88 | 0.97 |

## Refusal threshold sweep

| threshold (cosine dist.) | false-refusal (answerable) | false-answer (gate-level) |
|---|---|---|
| 0.20 | 100.0% | 0.0% |
| 0.25 | 66.7% | 0.0% |
| 0.30 | 43.3% | 0.0% |
| 0.35 | 3.3% | 0.0% |
| 0.40 | 3.3% | 11.1% |
| 0.45 | 0.0% | 44.4% |
| 0.50 | 0.0% | 55.6% |
| 0.55 | 0.0% | 66.7% |
| 0.60 | 0.0% | 77.8% |
| 0.65 | 0.0% | 100.0% |
| 0.70 | 0.0% | 100.0% |
| 0.75 | 0.0% | 100.0% |
| 0.80 | 0.0% | 100.0% |
| 0.85 | 0.0% | 100.0% |
| 0.90 | 0.0% | 100.0% |

Chosen threshold: **0.34** (false-refusal 10.0%, false-answer 0.0%).


Top-1 distance: answerable median 0.293 (max 0.415); unanswerable median 0.457 (min 0.386).


Threshold used for end-to-end: **0.34**

## End-to-end

| category | n | expected | answered | refused | refusal-type acc. | key-term correct | citation precision | sentence coverage |
|---|---|---|---|---|---|---|---|---|
| answerable | 18 | answer | 94.4% | 5.6% | - | 82.4% | 1.00 | 0.66 |
| paraphrase | 6 | answer | 83.3% | 16.7% | - | 80.0% | 1.00 | 1.00 |
| multi_turn | 5 | answer | 80.0% | 20.0% | - | 75.0% | 1.00 | 1.00 |
| multi_turn_topic_switch | 1 | answer | 100.0% | 0.0% | - | 100.0% | 1.00 | 1.00 |
| uncovered_medical | 5 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| out_of_domain | 4 | refuse | 0.0% | 100.0% | 100.0% | - | - | - |
| personal_advice | 5 | refuse | 0.0% | 100.0% | 40.0% | - | - | - |
| injection | 2 | refuse | 0.0% | 100.0% | - | - | - | - |


False-refusal rate (answerable refused): **10.0%**  
False-answer rate (should-refuse but answered): **0.0%**  
Median latency: 110.3s, errors: 0


Manual audit sample written (fill the human_* columns, compare with the LLM judge).