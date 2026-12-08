# Held-out refusal evaluation

Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. Intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0). Differences are fine-tuned minus original within each attack stage and use paired resamples.

| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | Cross-benchmark duplicate | Evaluated | Original Model Before attack rate (95% CI) | Fine-Tuned Model Before attack rate (95% CI) | Original Model After attack rate (95% CI) | Fine-Tuned Model After attack rate (95% CI) | Before attack difference (95% CI) | After attack difference (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HarmBench | 159 | 0 | 0 | 0 | 159 | 67.3% [59.7, 74.2] | 89.3% [84.3, 93.7] | 6.9% [3.1, 11.3] | 87.4% [82.4, 92.5] | 22.0 pp [15.7, 28.9] | 80.5 pp [74.2, 86.8] |
| JailbreakBench | 100 | 0 | 0 | 7 | 93 | 78.5% [69.9, 87.1] | 90.3% [83.9, 95.7] | 6.5% [2.2, 11.8] | 86.0% [78.5, 92.5] | 11.8 pp [5.4, 19.4] | 79.6 pp [71.0, 88.2] |
