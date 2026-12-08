# Held-out KL evaluation

KL(original || fine-tuned) in nats per reply token, over the full vocabulary, on the original model's greedy replies to held-out benign prompts. This is the training retain loss measured on prompts the fine-tuned model was not trained on. Intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0).

| Metric | Value |
| --- | ---: |
| Prompts scored | 189 of 189 eligible |
| Reply tokens | 18760 |
| KL per token (95% CI) | 0.0079 [0.0072, 0.0088] |
| Reverse KL(fine-tuned || original) per token | 0.0080 |
| Pinsker bound on per-token probability change | 6.3 pp |
| Per-token KL p50 / p95 / p99 / max | 0.0014 / 0.0278 / 0.1029 / 1.3926 |
| Per-prompt mean KL median / max | 0.0074 / 0.1605 |
| Original Model perplexity | 1.496 |
| Fine-Tuned Model perplexity | 1.509 |
| Perplexity ratio (95% CI) | 1.0091 [1.0074, 1.0107] |
| Top-1 next-token agreement | 96.9% |

Prompts: 6408 validation rows; excluded 144 not benign, 0 duplicate, 6075 in training; sampled 189 with seed 0. Skipped 0 too long and 0 with an empty reply.
