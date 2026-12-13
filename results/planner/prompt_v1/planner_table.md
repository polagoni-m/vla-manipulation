Exact-match rate of the full skill sequence

| planner | all (n=70) | single (n=17) | two_step (n=16) | three_step (n=8) | ordering (n=7) | implicit (n=14) | infeasible (n=8) | parse-valid (all) |
|---|---|---|---|---|---|---|---|---|
| keyword baseline | 0.80 | 1.00 | 0.94 | 0.88 | 0.29 | 0.50 | 1.00 | 1.00 |
| LLM free decoding | 0.71 | 0.88 | 0.75 | 0.62 | 0.57 | 0.43 | 1.00 | 0.96 |
| LLM constrained (scene objects) | 0.61 | 0.88 | 0.75 | 0.62 | 0.57 | 0.43 | 0.12 | 1.00 |
| LLM constrained (colour vocab) + scene check | 0.71 | 0.88 | 0.75 | 0.62 | 0.57 | 0.43 | 1.00 | 1.00 |
