### Retrieval ablation

| Chunker | Mode | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Doc hit@5 | p50 ms |
|---|---|---|---|---|---|---|---|---|
| markdown | bm25 | 0.448 | 0.655 | 0.724 | 0.828 | 0.567 | 0.897 | 68 |
| markdown | dense | 0.448 | 0.603 | 0.707 | 0.759 | 0.544 | 0.862 | 18 |
| markdown | hybrid | 0.466 | 0.707 | 0.810 | 0.845 | 0.598 | 0.931 | 91 |
| markdown | hybrid_rerank | 0.534 | 0.741 | 0.810 | 0.897 | 0.641 | 0.897 | 1566 |
| fixed | bm25 | 0.431 | 0.707 | 0.793 | 0.828 | 0.578 | 0.879 | 66 |
| fixed | dense | 0.448 | 0.690 | 0.759 | 0.776 | 0.579 | 0.810 | 16 |
| fixed | hybrid | 0.569 | 0.776 | 0.828 | 0.845 | 0.675 | 0.914 | 98 |
| fixed | hybrid_rerank | 0.603 | 0.741 | 0.810 | 0.879 | 0.688 | 0.897 | 1923 |

#### Hit@5 by question type

| Chunker | Mode | lexical | semantic |
|---|---|---|---|
| markdown | bm25 | 0.850 | 0.658 |
| markdown | dense | 0.750 | 0.684 |
| markdown | hybrid | 0.900 | 0.763 |
| markdown | hybrid_rerank | 0.950 | 0.737 |
| fixed | bm25 | 1.000 | 0.684 |
| fixed | dense | 0.800 | 0.737 |
| fixed | hybrid | 0.950 | 0.763 |
| fixed | hybrid_rerank | 0.950 | 0.737 |
