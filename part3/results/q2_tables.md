## Q2 sweep (fold 0)

| Model | Loss | r | Modules | Tweets | Epochs | Seed | Macro-F1 | Trainable params | Train time (s) | Peak GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 1.5B | answer-only | 8 | qkvo | all 38k | 1 | 0 | 0.737 | 2,179,072 | 274 | 4.74 |
| Qwen 0.5B | answer-only | 32 | qkvo | all 38k | 1 | 0 | 0.732 | 4,325,376 | 156 | 1.96 |
| Qwen 0.5B | answer-only | 8 | qkvo | all 38k | 3 | 0 | 0.730 | 1,081,344 | 468 | 1.92 |
| Qwen 0.5B | answer-only | 8 | qkvo | all 38k | 2 | 0 | 0.727 | 1,081,344 | 298 | 1.92 |
| Qwen 0.5B | answer-only | 8 | qkvo | all 38k | 1 | 0 | 0.725 | 1,081,344 | 153 | 1.92 |
| Qwen 0.5B | answer-only | 8 | qkvo | all 38k | 1 | 1 | 0.722 | 1,081,344 | 151 | 1.92 |
| Qwen 0.5B | answer-only | 8 | qkvo | all 38k | 1 | 2 | 0.721 | 1,081,344 | 150 | 1.92 |
| Qwen 0.5B | answer-only | 4 | qkvo | all 38k | 1 | 0 | 0.717 | 540,672 | 154 | 1.91 |
| Qwen 0.5B | answer-only | 8 | qv | all 38k | 1 | 0 | 0.715 | 540,672 | 125 | 1.87 |
| Qwen 0.5B | full (tutorial) | 32 | qkvo | all 38k | 1 | 0 | 0.708 | 4,325,376 | 168 | 1.96 |
| Qwen 1.5B | full (tutorial) | 8 | qkvo | all 38k | 1 | 0 | 0.705 | 2,179,072 | 298 | 4.74 |
| Qwen 0.5B | answer-only | 8 | qkvo | 5,000 | 5 | 0 | 0.705 | 1,081,344 | 103 | 1.87 |
| Qwen 0.5B | full (tutorial) | 8 | qkvo | all 38k | 1 | 0 | 0.695 | 1,081,344 | 179 | 1.92 |
| Qwen 0.5B | full (tutorial) | 4 | qkvo | all 38k | 1 | 0 | 0.687 | 540,672 | 167 | 1.91 |
| Qwen 0.5B | full (tutorial) | 8 | qv | all 38k | 1 | 0 | 0.678 | 540,672 | 143 | 1.87 |
| Qwen 0.5B | answer-only | 8 | qkvo | 500 | 20 | 0 | 0.636 | 1,081,344 | 43 | 1.75 |
| Qwen 0.5B | answer-only | 8 | qkvo | 5,000 | 1 | 0 | 0.628 | 1,081,344 | 23 | 1.87 |
| Qwen 0.5B | full (tutorial) | 8 | qkvo | 5,000 | 1 | 0 | 0.580 | 1,081,344 | 26 | 1.87 |
| Qwen 0.5B | answer-only | 8 | qkvo | 500 | 1 | 0 | 0.438 | 1,081,344 | 6 | 1.75 |
| Qwen 0.5B | full (tutorial) | 8 | qkvo | 500 | 1 | 0 | 0.359 | 1,081,344 | 6 | 1.75 |

## Final configurations (5 folds)

| Model | Loss | r | Macro-F1 (mean ± sd) | Trainable params | Train time per fold (s) | Peak GB |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 1.5B | answer-only | 8 | 0.731 ± 0.005 | 2,179,072 | 274 | 4.75 |
| Qwen 0.5B | answer-only | 32 | 0.724 ± 0.006 | 4,325,376 | 154 | 1.97 |
| Qwen 0.5B | answer-only | 8 | 0.716 ± 0.005 | 1,081,344 | 153 | 1.93 |
| Qwen 0.5B | full (tutorial) | 8 | 0.689 ± 0.003 | 1,081,344 | 170 | 1.93 |
