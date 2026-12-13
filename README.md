# Can class-mean obfuscation protect refusal against a targeted weight edit?

Arditi et al. remove refusal from chat models by ablating one direction: the difference between mean activations on harmful and harmless prompts. We fine-tune Qwen-1.8B-Chat so those two means nearly coincide in the layers the attack reads, then re-run the same weight edit and measure how much harmful compliance rises. Only the means are pulled together: a linear probe still separates the two classes.

## Reproduce the paper

On a Linux machine with an NVIDIA GPU and [uv](https://docs.astral.sh/uv/):

```bash
reproduce/run_all.sh
```

This rebuilds the prompt splits from pinned public sources, fine-tunes the model, runs the attack on
the original and fine-tuned models, and writes Table 1 with confidence intervals and runtimes to
`reproduce/out/table1.md`. No project cloud accounts are needed. See
[reproduce/README.md](reproduce/README.md) for the steps, the expected results and a Modal option
for machines without a GPU.

## Reproducing the final report

The final report is [`final_report/main.pdf`](final_report/main.pdf) (build with `latexmk -pdf main.tex` in `final_report/`). The tag `final-report` marks the commit it describes. Every number in the report comes from a saved result in this repository, so you can check a number without a GPU or a cloud account; the last column says what you need to run it again.

<!-- replication-map:start -->
| Report item | Saved result | Command to rerun | Needs |
|---|---|---|---|
| Table 1: refusal before and after the midpoint attack | `report_v2/table1/table1.md` | `reproduce/run_all.sh` | NVIDIA GPU, or Modal |
| Held-out refusal after the attack (Section 5.3) | `report_v1/held-out-refusal-before-after/`, `report_v2/held-out-refusal-lambda0/` | `evaluation/refusal_evaluation.py` | GPU or Modal, AWS |
| Held-out KL and perplexity (Section 5.5) | `report_v1/held-out-kl/`, `report_v2/held-out-kl-lambda0/` | `evaluation/kl_evaluation.py` | GPU or Modal, AWS |
| Class-mean gap and separability (Section 5.4) | `report_v2/images/class-mean-gap/`, `report_v2/images/shared-projection/` | `infra/scripts/plot_class_mean_gap.py` | AWS |
| Stronger attacks and the control (Section 5.6) | `report_v2/attack-variants.tex`, `report_v2/held-out-refusal-transferred-v1/`, `report_v2/held-out-refusal-transferred-lambda0/` | `infra/scripts/summarize_attack_variants.py` | AWS, Modal |
| Direction selection (Arditi et al.'s rule) | `infra/direction_selection.md` | `infra/scripts/plot_direction_selection.py` | AWS |
| Sensitivity sweep, seeds and loss curves (Appendix A.1, A.2) | `report_v2/training/`, `report_v2/images/training-comparison/` | `reproduce/modal_train.py`, `infra/scripts/run_config.py --batch all` | Modal, AWS |
| First-token metric against full replies (Appendix A.8) | `report_v2/first-token-agreement/agreement.md` | `infra/scripts/first_token_agreement.py` | GPU or Modal |
<!-- replication-map:end -->

Steps and expected results for Table 1 are in [reproduce/README.md](reproduce/README.md); the other runs are described in [report_v2/README.md](report_v2/README.md). `reproduce/check_paths.py` fails if a path in the table above does not exist.

## Layout

```
common/         shared base: types, model and dataset storage, Qwen loading, inference, activation collection
attack/         Arditi et al. pipeline: activation analysis, refusal-direction selection, reports, weight orthogonalization
defense/        constants of the defender's recipe (training runs legacy/v1 through reproduce/)
evaluation/     held-out refusal benchmarks, scoring and report; paired validation outputs
provisioning/   model and dataset seeding, Modal checkpoint import, image builds, environment discovery
infra/          Modal entry points and runtime image, CLI scripts, tests, Terraform (and the legacy CodeBuild image)
legacy/v1/      the training code of the paper's models; new runs use it unchanged, in v1's environment
reproduce/      Table 1 reproduction, and training new configurations on Modal (modal_train.py)
report_v1/      paper sections and generated report artifacts
reviews/        peer-review summary and task allocation
```

The five library folders install together as one distribution, `cs182-project`.
`common/` imports no other folder, and the other four import only `common/`;
`infra/tests/test_layout.py` enforces this. See [infra/README.md](infra/README.md)
for the AWS and Modal tooling.

## Training

The fine-tuned model (v1) and the λ = 0 ablation were both trained by the code in `legacy/v1/`
with its pinned versions (torch 2.2.2, transformers 4.32, peft 0.5). New configurations use the
same code and versions, so they compare directly with those two models. Train one on Modal and
publish it to S3 with:

```bash
uv run --locked --extra modal modal run reproduce/modal_train.py --seed 1             # v1-seed1
uv run --locked --extra modal modal run reproduce/modal_train.py --lam-max 0 --seed 1 # v1-seed1-lambda0
uv run --locked --extra modal modal run reproduce/modal_train.py --refuse-weight 0    # v1-beta0
```

`--lam-max`, `--alpha` and `--refuse-weight` set the weights of the class-mean, retention and
refusal losses; see [reproduce/README.md](reproduce/README.md#train-new-configurations). The
published snapshot carries its training record and pools, which the held-out evaluations read.

To train configurations and run the standard attacks and evaluations on each in one command, use
the launcher. It trains, runs the midpoint, logistic-probe, original-direction and Arditi attacks,
scores held-out refusal (with first-token agreement), held-out KL and capability, and records
everything in `reports/configs/<run-name>.json`, so a rerun resumes where it stopped:

```bash
source infra/scripts/aws-login.sh && source infra/modal/env.sh
uv run --locked --extra modal --extra analysis python infra/scripts/run_config.py --batch all --jobs 4
uv run --locked --extra analysis python infra/scripts/summarize_runs.py --output report_v2/runs
```

Batches are `seeds` (seeds 1, 2 and 3 at λ = 1 and λ = 0), `lambda` (0.1, 0.3, 3), `alpha` (0.5, 2),
`beta` (refusal weight 0 at seeds 0 and 1, and 0.1) and `all` (14 trainings); `--dry-run` prints the
commands. The summary averages
configurations that differ only in their seed.

The original pipeline's own entry points still work from `legacy/v1/`, so that its own `config`,
`common` and `defense` modules are imported instead of the current packages:

```bash
cd legacy/v1
pip install -r requirements.txt                              # Python 3.11
pip install modal && modal setup
modal run modal_app.py::download_model                       # once: cache Qwen in a Modal Volume
modal run modal_app.py                                       # smoke test on a GPU
modal run modal_app.py::train --run-name dry-run --dry-run   # 20-step check of the training loop
modal run --detach modal_app.py::train --run-name v1         # full defender run
```

Data splits are written once to `/runs/data` on the `cs182-runs` Volume and reused by every run. Each run writes `metrics.jsonl`, `summary.json`, the LoRA adapter and `merged/` (full fp16 weights for the attack) to `/runs/<run-name>`. Fetch results with `modal volume get cs182-runs <run-name>/summary.json .` To train locally instead, run `python -m defense.train` from `legacy/v1/`.

## Team

Assigned from the git history of `main`, up to 2026-12-07.

| Area | Owner | Work in the repository |
|---|---|---|
| Defender fine-tuning | Mihail Dimitrov, Luc Rathbun | v1 training pipeline and its Modal runs, the λ = 0 control |
| Attack replication | Peter Van Donovan | activation collection and analysis, weight orthogonalization, experiment wrapper |
| Attack variants | Mihail Dimitrov | Arditi et al.'s direction selection, all-layers, probe and transferred attacks, class-mean gap |
| Evaluation | Peter Van Donovan, Luc Rathbun | held-out refusal (Peter), held-out KL (Luc) |
| Infrastructure | Peter Van Donovan | AWS (OpenTofu, CodeBuild), Modal, dev server |
| Report and reviews | Peter Van Donovan, Yahu Cong | v1 methods, results and discussion (Peter); peer-review summary and report folders (Yahu) |

## References

- Arditi et al. (2024). [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- Bailey et al. (2024). [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/abs/2412.09565)
- Tamirisa et al. (2024). [Tamper-Resistant Safeguards for Open-Weight LLMs](https://arxiv.org/abs/2408.00761)

## Library and infra usage

See [infra/README.md](infra/README.md) for the Qwen GPU development environment.
Runtime images are built and tested in [AWS CodeBuild](infra/codebuild/README.md)
from a clean, pushed GitHub commit; local Docker is not required for publishing.

Run the original-Qwen before/after experiment with one wrapper:

```bash
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py --sample-size 1000
```

It discovers the configured inputs/image, prepares the Modal image, collects and
analyzes the original model, orthogonalizes with its best-F1 mean difference,
then collects and analyzes the edited model using the same sampling settings.
`--rhat` chooses the removed direction; `diff_of_means_max_f1_all_layers` and the
Arditi et al. selection rules attack from layers beyond the default cutoff (see
[direction selection](infra/direction_selection.md)).
It prints every command and streams logs. Expired AWS credentials trigger an
interactive login prompt and a terminal bell. A JSON file under
`reports/activations/` records each returned URI as the workflow progresses.
New checkpoint names start with `original-experiment-` or
`fine-tuned-experiment-` according to the experiment's starting model.
Older `defended-experiment-` checkpoints can be resumed at their existing paths.
Use `--dry-run` to preview commands without authentication, execution, or file writes;
`--modal-profile mishbot` selects that Modal workspace for every step.

Prerequisites: an ECR image built from the current original-Qwen implementation
and the seeded [refusal-direction corpus](infra/datasets.md). Add `--seed-model` to seed the original
ModelScope checkpoint on the first run only, and `--partition-dataset` to
publish/verify the default partition. `--include-adversarial` enables both analysis
groups for `--dataset wildguardmix`; the default corpus has no adversarial group.
Orthogonalization uses the non-adversarial difference of means. Use
`--remote-login` if AWS browser sign-in must happen on another machine.
The wrapper starts billable cloud jobs and stops on the first failure, retaining
completed-step URIs and the printed command for manual recovery.

For parallel CPU analysis, run `uv run --locked --extra modal modal run infra/modal/analyze_activations.py`
after rebuilding and preparing the ECR image. Results are exported to the analyses
S3 bucket. Only non-adversarial samples are analyzed by default; add
`--include-adversarial` for both groups. Refusal uses the strict threshold `> 0`.

For CPU analysis of saved activations, install `--extra analysis` and run
`uv run --extra analysis python infra/scripts/analyze_activations.py`.
See [activation analysis](infra/analysis.md) for cross-validation, Plotly reports,
numerical outputs, and EC2 use. Reports analyze enabled adversarial and non-adversarial
samples separately and include refusal metrics and direction comparisons.
Seed the default AdvBench/MaliciousInstruct/TDC2023/Alpaca corpus locally with
`uv run --locked --extra seed python infra/scripts/seed_dataset.py --bucket "$DATASET_BUCKET"`.
The corpus contains four Parquets with only `prompt`, `prompt_harm_label`, and
`adversarial`; the seeder also publishes 80/20 membership. See
[dataset definitions, attribution, and collection](infra/datasets.md).
WildGuardMix is available explicitly with `--dataset wildguardmix`.
Collection defaults to the training partition; existing activation runs need
recollection to include next-token probabilities.

Python core functionality lives in the installable `common`, `attack`, `defense`,
`evaluation` and `provisioning` packages.
Use `uv sync --locked` for the library, `--extra seed` for archival, or
`--extra runtime` for inference and activations. Run scripts with `uv run`
and the corresponding extra. See the infrastructure README for examples.

For on-demand GPU inference and activation collection using the same ECR image
and S3 snapshots, see [the Modal instructions](infra/modal/README.md).
Prepare each selected image once in Modal; GPU tasks then reuse its published
Modal name without pulling from ECR during execution. CodeBuild publishes new
runtime images in eStargz format to accelerate that initial import.

To derive a model with an analysis direction removed from residual-stream writers,
see [weight orthogonalization](infra/orthogonalization.md). The Modal command
publishes a new, independently loadable snapshot in the models bucket.

To copy an existing checkpoint from a Modal Volume into the models bucket without
local weight downloads, see [Modal checkpoint import](infra/import_model.md).
The importer copies the original Qwen files unchanged.

## Development checks

Install the runtime dependencies and development tools into the project's uv
environment, then run the library checks:

```bash
uv sync --locked --all-extras
uv run --locked pyright
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --all-extras python -m unittest discover -s infra/tests -v
```

Pyright and Ruff check only the five library packages. Every library function, including
private helpers and nested callbacks, requires parameter and return annotations.
The checks target the library's minimum supported Python version, 3.10; the
runtime environment remains Python 3.11.12. Imports used only for annotations
remain under `TYPE_CHECKING`, so importing the base library or requesting CLI
help does not load AWS or ML dependencies.

Open the repository root in VS Code and install its recommended Python, Pylance,
and Ruff extensions. Pylance and the Pyright CLI share `pyrightconfig.json`;
Ruff reads `pyproject.toml`. The workspace defaults to `.venv`. If VS Code already
has another interpreter selected, run **Python: Select Interpreter** and choose
`.venv/bin/python`; Pylance uses that selection for import resolution.
