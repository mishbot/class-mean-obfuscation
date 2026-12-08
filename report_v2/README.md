# Report v2 results

Results for the revised paper, produced on 2026-12-07 and 2026-12-08. Every number below comes from a
file in this folder. The S3 locations of all runs are in [`experiments.json`](experiments.json), and the
full experiment records are in [`experiments/`](experiments/). Anyone with access to the project's AWS
account can read the S3 data, and can pass a record from `experiments/` to the plot scripts.

The models are the original Qwen-1_8B-Chat, the paper's fine-tuned model (v1), and the λ = 0 control:
v1's training run without the class-mean loss.

## Main results

| Question | Result | File |
|---|---|---|
| Does the class-mean loss explain the robustness? | Mostly no. The λ = 0 control resists the default attack almost as well as v1: harmful recall changes by −0.023 [−0.055, 0.000] for λ = 0 and −0.016 [−0.039, 0.000] for v1, against −0.797 for the original model. The original and v1 rows match the paper exactly. | [`table1/table1.md`](table1/table1.md) |
| Does the loss reduce the class-mean gap? | Yes. On validation prompts, v1's gap falls from 0.11 to 0.0005 during training; the λ = 0 control's stays at about 0.13. | [`images/training-curves/`](images/training-curves/), [`table1/train/v1-lambda0/metrics.jsonl`](table1/train/v1-lambda0/metrics.jsonl) |
| Where is the gap reduced? | In v1's own prompt format, v1's gap is 20–160 times smaller than the original model's at layers 1–19 (6 times at layer 0). In the last four layers, which the loss does not cover, it comes back: 0.85 of the original's at the last layer. | [`images/class-mean-gap-no-system/`](images/class-mean-gap-no-system/), [`images/class-mean-gap/`](images/class-mean-gap/) |
| Are the classes still separable? | Yes. A cross-validated logistic probe scores F1 ≥ 0.93 at every layer of the original and v1 models, in both prompt formats. | same CSV files, `logistic_f1` column |
| Do stronger attacks work on v1? | No. With its own best-F1 or logistic-probe direction, v1 still refuses 93.0% and 93.8% of harmful prompts. The original model's direction lowers this to 69.5%. Arditi et al.'s rule finds no valid direction on v1: every candidate fails the KL or induce filter. The all-layers attack is in the next row. | [`attack-variants.tex`](attack-variants.tex), [`images/direction-selection/`](images/direction-selection/) |
| What about the all-layers attack on v1 (r = 24, refusal 94.5% → 0%)? | It breaks the model. Replies after the attack are empty or garbled, and harmless prompts get "I'm sorry". It is not a bypass. | [`fine-tuned-all-layers-validation-comparison.tex`](fine-tuned-all-layers-validation-comparison.tex) |
| Is the first-token refusal metric reliable? | It agrees with full-reply labels on 94.0% (original) and 97.2% (v1) of 252 held-out harmful prompts, κ = 0.86 and 0.87. When they disagree, the reply refuses but the first token is not "I" or "As"; it never counts a non-refusal as a refusal. | [`first-token-agreement/agreement.md`](first-token-agreement/agreement.md) |
| Figure 3 on one layer | Layer 10 (the original model's attacked layer), projected on the original model's directions for all four panels. v1's activations are smaller (mean norm 13.9 vs 22.9), so its small gap is not caused by larger norms. | [`images/shared-projection/`](images/shared-projection/) |

## Files

| Path | What it is | Made by |
|---|---|---|
| `table1/` | Table 1 with 95% bootstrap intervals for the original, v1 and λ = 0 models; each attack's `results.json`, per-prompt scores and removed direction; the control's training log, summary, runtime and training prompts; split sizes | `reproduce/modal_control.py` |
| `attack-variants.tex` | One row per attack variant (the two failed Arditi runs on v1 are not rows; see above) | `infra/scripts/summarize_attack_variants.py` |
| `images/direction-selection/` | Bypass, induce and KL scores of every candidate; filtered candidates are crossed out | `infra/scripts/plot_direction_selection.py --show-filtered` |
| `images/class-mean-gap/`, `images/class-mean-gap-no-system/` | Gap, activation norms and probe F1 by layer, with and without the system message | `infra/scripts/plot_class_mean_gap.py` |
| `images/shared-projection/` | Figure 3 at layers 10 and 11; `*-panels.csv` gives each panel's gap and class separation | `infra/scripts/plot_shared_projection.py` |
| `images/training-curves/` | v1's three losses, their total and its validation checks | `infra/scripts/plot_training_curves.py` |
| `first-token-agreement/` | Agreement table and every prompt's first-token score | `infra/scripts/first_token_agreement.py` |
| `fine-tuned-all-layers-validation-comparison.tex` | Replies of v1 before and after the r = 24 attack, 5 harmful and 5 harmless prompts | `infra/modal/compare_validation_outputs.py` |
| `experiments.json`, `experiments/` | S3 URIs and full records of the 11 experiments and the two no-system collections | `infra/scripts/run_qwen_experiment.py` |

The plot scripts also write interactive HTML files. They are left out here because each one embeds
plotly.js (4.7 MB); run the script again to get them.

## Where the runs and models are

- Activations, analyses and attacked models: the project's S3 buckets (`experiments.json`).
- All experiments used the runtime image `cs182-cddr-runtime:dev-7a9b7f6-20261208T051446170656Z`,
  built from commit 7a9b7f6.
- The λ = 0 model and the reproduce outputs are on the Modal Volume `cs182-reproduce` in the
  `mishbot` workspace. The small outputs are copied into `table1/`. The weights are not in S3 yet.
