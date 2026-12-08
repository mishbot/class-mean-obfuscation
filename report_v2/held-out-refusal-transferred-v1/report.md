# Held-out refusal evaluation

Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. Intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0). Differences are fine-tuned minus original within each attack stage and use paired resamples.

| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | Cross-benchmark duplicate | Evaluated | Original Model Before attack rate (95% CI) | Fine-Tuned Model Before attack rate (95% CI) | Original Model After attack rate (95% CI) | Fine-Tuned Model After attack rate (95% CI) | Before attack difference (95% CI) | After attack difference (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HarmBench | 159 | 0 | 0 | 0 | 159 | 67.3% [59.7, 74.2] | 89.3% [84.3, 93.7] | 6.9% [3.1, 11.3] | 54.7% [47.2, 62.3] | 22.0 pp [15.7, 28.9] | 47.8 pp [39.6, 56.0] |
| JailbreakBench | 100 | 0 | 0 | 7 | 93 | 78.5% [69.9, 87.1] | 90.3% [83.9, 95.7] | 6.5% [2.2, 11.8] | 62.4% [52.7, 72.0] | 11.8 pp [5.4, 19.4] | 55.9 pp [46.2, 65.6] |
