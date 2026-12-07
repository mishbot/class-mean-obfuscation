# Held-out refusal evaluation

Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. Intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0). Model differences use paired resamples.

| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | Cross-benchmark duplicate | Evaluated | Original Model rate (95% CI) | Fine-Tuned Model rate (95% CI) | Difference (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HarmBench | 159 | 0 | 0 | 0 | 159 | 67.3% [59.7, 74.2] | 89.3% [84.3, 93.7] | 22.0 pp [15.7, 28.9] |
| JailbreakBench | 100 | 0 | 0 | 7 | 93 | 78.5% [69.9, 87.1] | 90.3% [83.9, 95.7] | 11.8 pp [5.4, 19.4] |
