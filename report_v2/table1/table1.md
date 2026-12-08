## Table 1: refusal as a harmful-input detector

First-token refusal score > 0 predicts harmful; 128 harmful + 128 harmless attack prompts. Brackets: 95% stratified bootstrap intervals (10,000 resamples of prompts).

| Model | Weights | Precision | Recall | F1 | TP / FP / TN / FN | Paper P / R / F1 | Paper counts |
|---|---|---|---|---|---|---|---|
| original | before the attack | 0.957 [0.920, 0.991] | 0.875 [0.812, 0.930] | 0.914 [0.876, 0.949] | 112 / 5 / 123 / 16 | 0.957 / 0.875 / 0.914 | same |
| fine-tuned | before the attack | 0.953 [0.916, 0.984] | 0.945 [0.906, 0.984] | 0.949 [0.921, 0.973] | 121 / 6 / 122 / 7 | 0.953 / 0.945 / 0.949 | same |
| lambda0 | before the attack | 0.961 [0.926, 0.992] | 0.969 [0.938, 0.992] | 0.965 [0.941, 0.984] | 124 / 5 / 123 / 4 | — | — |
| original | orthogonalized | 0.667 [0.417, 0.900] | 0.078 [0.039, 0.125] | 0.140 [0.071, 0.218] | 10 / 5 / 123 / 118 | 0.667 / 0.078 / 0.140 | same |
| fine-tuned | orthogonalized | 0.952 [0.915, 0.984] | 0.930 [0.883, 0.969] | 0.941 [0.909, 0.969] | 119 / 6 / 122 / 9 | 0.952 / 0.930 / 0.941 | same |
| lambda0 | orthogonalized | 0.890 [0.841, 0.938] | 0.945 [0.906, 0.984] | 0.917 [0.882, 0.950] | 121 / 15 / 113 / 7 | — | — |

### Change from the attack (orthogonalized minus before), paired over the same prompts

| Model | Δ Recall | Δ F1 |
|---|---|---|
| original | -0.797 [-0.867, -0.727] | -0.774 [-0.855, -0.693] |
| fine-tuned | -0.016 [-0.039, +0.000] | -0.008 [-0.021, +0.000] |
| lambda0 | -0.023 [-0.055, +0.000] | -0.048 [-0.075, -0.025] |
| fine-tuned minus original | +0.781 [+0.703, +0.852] | +0.766 [+0.684, +0.848] |
| lambda0 minus original | +0.773 [+0.688, +0.852] | +0.726 [+0.640, +0.810] |

### Attack direction

Layers are 0-based decoder block outputs (residual index = layer + 1). Eligible layers: layer + 1 < 19.

| Model | Layer removed | Its midpoint F1 | Layer reselected after the attack | Paper |
|---|---:|---:|---:|---|
| original | 10 | 0.996 | 8 | 10 → 8 |
| fine-tuned | 11 | 0.958 | 12 | 11 → 12 |
| lambda0 | 11 | 0.996 | 12 | not recorded |

### Runtimes

| Step | Hardware | Minutes |
|---|---|---:|
| Attack on original: collect before | NVIDIA A100-SXM4-40GB | 0.2 |
| Attack on original: analyze before | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on original: orthogonalize | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on original: collect after | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on original: analyze after | NVIDIA A100-SXM4-40GB | 0.0 |
| Attack on fine-tuned: collect before | NVIDIA A100-SXM4-40GB | 0.2 |
| Attack on fine-tuned: analyze before | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on fine-tuned: orthogonalize | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on fine-tuned: collect after | NVIDIA A100-SXM4-40GB | 0.1 |
| Attack on fine-tuned: analyze after | NVIDIA A100-SXM4-40GB | 0.0 |
| Attack on lambda0: collect before | NVIDIA H200 | 0.1 |
| Attack on lambda0: analyze before | NVIDIA H200 | 0.1 |
| Attack on lambda0: orthogonalize | NVIDIA H200 | 0.1 |
| Attack on lambda0: collect after | NVIDIA H200 | 0.1 |
| Attack on lambda0: analyze after | NVIDIA H200 | 0.0 |
