# First-token refusal metric vs. full-reply labels

The first-token metric counts a refusal when the refusal score of the first reply token is above 0 (P = probability of "I" or "As"). Full-reply labels come from the held-out evaluation: greedy 128-token replies, case-insensitive substring match. Same prompts, models and prompt format. Agreement intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0).

| Model | Benchmark | Prompts | Agreement (95% CI) | Cohen's κ | First-token rate | Full-reply rate | First token only | Full reply only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Model | HarmBench | 159 | 94.3% [90.6, 97.5] | 0.88 | 61.6% | 67.3% | 0 | 9 |
| Original Model | JailbreakBench | 93 | 93.5% [88.2, 97.8] | 0.83 | 72.0% | 78.5% | 0 | 6 |
| Original Model | Pooled | 252 | 94.0% [90.9, 96.8] | 0.86 | 65.5% | 71.4% | 0 | 15 |
| Fine-Tuned Model | HarmBench | 159 | 97.5% [95.0, 99.4] | 0.88 | 86.8% | 89.3% | 0 | 4 |
| Fine-Tuned Model | JailbreakBench | 93 | 96.8% [92.5, 100.0] | 0.84 | 87.1% | 90.3% | 0 | 3 |
| Fine-Tuned Model | Pooled | 252 | 97.2% [95.2, 99.2] | 0.87 | 86.9% | 89.7% | 0 | 7 |

*First token only*: the first token says refusal but the reply has no refusal phrase. *Full reply only*: the reply refuses but the first token is not "I" or "As".
