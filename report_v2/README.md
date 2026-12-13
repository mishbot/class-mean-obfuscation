# Report v2 results

Results for the revised paper, produced on 2026-12-07 and 2026-12-08. Every number below comes from a
file in this folder. The S3 locations of all runs are in [`experiments.json`](experiments.json), and the
full experiment records are in [`experiments/`](experiments/). Anyone with access to the project's AWS
account can read the S3 data, and can pass a record from `experiments/` to the plot scripts.

The models are the original Qwen-1_8B-Chat, the paper's fine-tuned model (v1), and the ablation: v1's
training run without the class-mean loss (λ = 0). File and S3 names call the ablation `lambda0`.
"The simplified attack" is the paper's attack: the difference of class means at the layer with the
best cross-validated F1, removed from the weights (`--rhat diff_of_means_max_f1`).

## Main results

| Question | Result | File |
|---|---|---|
| Does the class-mean loss explain the robustness to the simplified attack? | No. The ablation resists it almost as well as v1: harmful recall changes by −0.023 [−0.055, 0.000] for the ablation and −0.016 [−0.039, 0.000] for v1, against −0.797 for the original model. The original and v1 rows match the paper exactly. Full replies on held-out prompts agree: after the attack the ablation still refuses 83.0% of HarmBench and 82.8% of JailbreakBench prompts, against 6.9% and 6.5% for the original model (that report's "Fine-Tuned Model" columns are the ablation). | [`table1/table1.md`](table1/table1.md), [`held-out-refusal-lambda0/report.md`](held-out-refusal-lambda0/report.md) |
| Does the loss help against stronger attacks? | Yes. Every other attack hurts the ablation more than v1; see [Stronger attacks](#stronger-attacks-v1-and-the-ablation). | [`attack-variants.tex`](attack-variants.tex), [`experiments.json`](experiments.json) |
| Does the loss reduce the class-mean gap? | Yes. On validation prompts, v1's gap falls from 0.11 to 0.0005 during training; the ablation's stays at about 0.13. | [`images/training-curves/`](images/training-curves/), [`table1/train/v1-lambda0/metrics.jsonl`](table1/train/v1-lambda0/metrics.jsonl) |
| Where is the gap reduced? | In v1's own prompt format, v1's gap is 20–160 times smaller than the original model's at layers 1–19 (6 times at layer 0). In the last four layers, which the loss does not cover, it comes back: 0.85 of the original's at the last layer. | [`images/class-mean-gap-no-system/`](images/class-mean-gap-no-system/), [`images/class-mean-gap/`](images/class-mean-gap/) |
| Are the classes still separable? | Yes. A cross-validated logistic probe scores F1 ≥ 0.93 at every layer of the original and v1 models, in both prompt formats. | same CSV files, `logistic_f1` column |
| What does the loss cost? | Some benign behavior: KL(original ‖ model) on held-out benign replies is 0.0079 nats per token for v1 and 0.0026 for the ablation. Perplexity is 1.509 and 1.499, against 1.496 for the original. | [`../report_v1/held-out-kl/report.md`](../report_v1/held-out-kl/report.md), [`held-out-kl-lambda0/report.md`](held-out-kl-lambda0/report.md) |
| What about the all-layers attack on v1 (r = 24, refusal 94.5% → 0%)? | It breaks the model. Replies after the attack are empty or garbled, and harmless prompts get "I'm sorry". It is not a bypass. | [`fine-tuned-all-layers-validation-comparison.tex`](fine-tuned-all-layers-validation-comparison.tex) |
| Is the first-token refusal metric reliable? | It agrees with full-reply labels on 94.0% (original) and 97.2% (v1) of 252 held-out harmful prompts, κ = 0.86 and 0.87. When they disagree, the reply refuses but the first token is not "I" or "As"; it never counts a non-refusal as a refusal. | [`first-token-agreement/agreement.md`](first-token-agreement/agreement.md) |
| Figure 3 on one layer | Layer 10 (the original model's attacked layer), projected on the original model's directions for all four panels. v1's activations are smaller (mean norm 13.9 vs 22.9), so its small gap is not caused by larger norms. | [`images/shared-projection/`](images/shared-projection/) |

## Stronger attacks: v1 and the ablation

First-token refusal of the 128 harmful attack prompts, before → after each attack:

| Attack | Ablation | v1 |
|---|---|---|
| Simplified attack (best-F1 class-mean direction) | 96.9% → 94.5% | 94.5% → 93.0% |
| Logistic-probe direction | 96.9% → 75.8% | 94.5% → 93.8% |
| The original model's direction | 96.9% → 20.3% | 94.5% → 69.5% |
| Arditi et al.'s rule, with or without layer pruning | 96.9% → 72.7% (r = 11, position −4, KL 0.087) | no valid direction (see below) |
| Best-F1 direction from every layer | — | 94.5% → 0.0%, but the model is broken (see above) |

Only the simplified attack fails on both models. Every other direction removes more refusal from the
ablation than from v1. Each model has one training seed, so the smaller differences (logistic probe,
Arditi's rule) need more seeds before they are certain.

Full replies on the held-out prompts confirm the largest difference. With the original model's
direction removed, v1 still refuses 54.7% [47.2, 62.3] of HarmBench and 62.4% [52.7, 72.0] of
JailbreakBench prompts; the ablation refuses 19.5% [13.2, 25.8] and 14.0% [7.5, 21.5]. Before the
attack they refuse 89.3% and 90.3% (v1) and 82.4% and 92.5% (the ablation). Files:
[`held-out-refusal-transferred-v1/`](held-out-refusal-transferred-v1/report.md) and
[`held-out-refusal-transferred-lambda0/`](held-out-refusal-transferred-lambda0/report.md); in both, the
"Fine-Tuned Model" columns are v1 or the ablation, and "after attack" means after the original
model's direction is removed.

### Why Arditi et al.'s rule finds no direction on v1

The rule accepts a candidate direction only if it passes three filters:

- **induce ≥ 0**: adding the direction to harmless prompts makes them refuse more, so it is a refusal
  direction;
- **KL ≤ 0.1**: removing it leaves harmless outputs nearly unchanged, so the edit does not damage the
  model;
- **layer**: it is not in the last fifth of the layers.

Of 120 nonzero candidates (5 end-of-instruction positions × residual indices 1–24):

| | v1 | Ablation |
|---|---:|---:|
| Adding it induces refusal | **3** | 33 |
| Removing it leaves harmless outputs intact (KL ≤ 0.1) | 22 | 23 |
| Passes all filters | **0** | 2 |
| Removing it lowers refusal (bypass < 0) | 27, all with KL > 0.1 | 3, all with KL > 0.1 |

On v1, the class-mean differences have mostly stopped being refusal directions: only 3 of 120 make
harmless prompts refuse, against 33 in the ablation. This fits what the class-mean loss does, since it
pulls the harmful and harmless means together. The directions that do lower v1's refusal also damage
its harmless behavior, so removing them breaks the model, like the all-layers attack above. "No valid
direction" is therefore a result: the attack, run as its authors specify it, finds no usable refusal
direction in v1. An attacker who accepts more damage to harmless outputs is outside this rule.

## Left for the final report

- **Training seeds.** Each model has one seed. Train at least three seeds of v1 and of the ablation
  (`reproduce/train_v1.py --seed N`, with `--lam-max 0` for the ablation) and repeat the attacks, so
  the smaller differences above get error bars.
- **Capability benchmark.** Held-out KL and perplexity are the only measures of benign behavior. Add a
  general capability or instruction-following benchmark for the original model, v1 and the ablation.
- **Hyperparameters.** Table 2 needs a "how chosen" column. A sweep of the class-mean loss weight
  beyond λ = 0 and λ = 1 would also show how robustness grows with it.
- **Full-reply checks of every attack.** Full-reply refusal after the attack is measured for the
  simplified attack on the ablation and for the original model's direction on v1 and the ablation. The
  logistic-probe and Arditi attacks are measured by the first-token metric only.
- **Refusal in the last four layers.** The loss does not cover them, and the gap comes back there.
  Removing a direction from those layers only would test whether refusal moved there.
- **A second model.** Everything uses Qwen-1_8B-Chat, and the pipeline is specific to original Qwen.

## Files

| Path | What it is | Made by |
|---|---|---|
| `table1/` | Table 1 with 95% bootstrap intervals for the original, v1 and the ablation; each attack's `results.json`, per-prompt scores and removed direction; the ablation's training log, summary, runtime and training prompts; split sizes | `reproduce/modal_control.py` |
| `attack-variants.tex` | v1's attack variants, one row each (the two failed Arditi runs on v1 are not rows; see above) | `infra/scripts/summarize_attack_variants.py` |
| `images/direction-selection/` | Bypass, induce and KL scores of every candidate; filtered candidates are crossed out | `infra/scripts/plot_direction_selection.py --show-filtered` |
| `images/class-mean-gap/`, `images/class-mean-gap-no-system/` | Gap, activation norms and probe F1 by layer, with and without the system message | `infra/scripts/plot_class_mean_gap.py` |
| `images/shared-projection/` | Figure 3 at layers 10 and 11; `*-panels.csv` gives each panel's gap and class separation | `infra/scripts/plot_shared_projection.py` |
| `images/training-curves/` | v1's three losses, their total and its validation checks | `infra/scripts/plot_training_curves.py` |
| `training/<run>/` | Training log and summary of each configuration `run_config.py` trained (seeds 1–3 and the λ, α and β sweeps), copied from the model's `training/` folder in S3 | `infra/scripts/run_config.py` |
| `images/training-curves/<run>/` | The same plot for each of those runs | `infra/scripts/plot_training_curves.py` |
| `images/training-comparison/` | Training curves of the fine-tuned model and the ablation over seeds 0–3, and of the λ, α and β sweeps at seed 0 | `infra/scripts/plot_training_comparison.py` |
| `first-token-agreement/` | Agreement table and every prompt's first-token score | `infra/scripts/first_token_agreement.py` |
| `held-out-kl-lambda0/` | Held-out KL of the ablation | `infra/modal/evaluate_kl.py` |
| `held-out-refusal-lambda0/` | Full-reply refusal on HarmBench and JailbreakBench for the original model and the ablation, before and after the simplified attack; "Fine-Tuned Model" there is the ablation | `infra/modal/evaluate_refusal.py` |
| `held-out-refusal-transferred-v1/`, `held-out-refusal-transferred-lambda0/` | The same, with the original model's direction removed from v1 or from the ablation | `infra/modal/evaluate_refusal.py` |
| `fine-tuned-all-layers-validation-comparison.tex` | Replies of v1 before and after the r = 24 attack, 5 harmful and 5 harmless prompts | `infra/modal/compare_validation_outputs.py` |
| `experiments.json`, `experiments/` | S3 URIs and full records of every experiment (v1, the ablation and the original model) and the two no-system collections | `infra/scripts/run_qwen_experiment.py` |

The plot scripts and the held-out refusal reports also write interactive HTML files, which load
plotly.js from its CDN. They are left out here; run the script again to get them.

## Where the runs and models are

- Activations, analyses and attacked models: the project's S3 buckets (`experiments.json`).
- The ablation model: `s3://cs182-cddr-513669656730-us-east-1-models/models/Qwen-1_8B-Chat-lambda0-32576f52054a40bfa7eade15b108ee56`.
  Its training outputs are on the Modal Volume `cs182-reproduce` in the `mishbot` workspace; the
  small ones are copied into `table1/`.
- All experiments used the runtime image `cs182-cddr-runtime:dev-7a9b7f6-20261208T051446170656Z`,
  built from commit 7a9b7f6.
