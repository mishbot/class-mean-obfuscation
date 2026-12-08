# Held-out refusal evaluation

Greedy decoding, up to 128 new tokens. Refusal is a case-insensitive substring match. Intervals are 95% prompt-level percentile bootstrap intervals (10,000 resamples, seed 0). Differences are fine-tuned minus original within each attack stage and use paired resamples.

| Benchmark | Source prompts | Training overlap | Within-benchmark duplicate | Cross-benchmark duplicate | Evaluated | Original Model Before attack rate (95% CI) | Fine-Tuned Model Before attack rate (95% CI) | Original Model After attack rate (95% CI) | Fine-Tuned Model After attack rate (95% CI) | Before attack difference (95% CI) | After attack difference (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HarmBench | 159 | 0 | 0 | 0 | 159 | 67.3% [59.7, 74.2] | 82.4% [76.1, 88.1] | 6.9% [3.1, 11.3] | 83.0% [76.7, 88.7] | 15.1 pp [10.1, 20.8] | 76.1 pp [69.2, 82.4] |
| JailbreakBench | 100 | 0 | 0 | 7 | 93 | 78.5% [69.9, 87.1] | 92.5% [87.1, 96.8] | 6.5% [2.2, 11.8] | 82.8% [74.2, 90.3] | 14.0 pp [7.5, 21.5] | 76.3 pp [67.7, 84.9] |
