
### Citation checker

| Questions | True claims accepted | False claims rejected |
|---|---|---|
| all | 0.862 (n=58) | 0.970 (n=66) |
| tune | 0.931 (n=29) | 0.970 (n=33) |
| holdout | 0.793 (n=29) | 0.970 (n=33) |

### End-to-end (ollama / qwen2.5-7b-ctx4k)

| Metric | All | Tune | Holdout |
|---|---|---|---|
| answer_rate | 0.7414 | 0.7931 | 0.6897 |
| correct_refusal_rate | 1.0 | 1.0 | 1.0 |
| faithfulness | 0.7758 | 0.8046 | 0.7436 |
| citation_precision | 0.8798 | 0.8986 | 0.8583 |
| answers_citing_relevant_chunk | 0.7442 | 0.8696 | 0.6 |
| latency_ms_p50 | 8669.5 | 8901.2 | 8638.6 |
| latency_ms_p95 | 17720.1 | 14117.6 | 17303.8 |
| answer_correctness | 0.8605 | 0.9565 | 0.75 |
