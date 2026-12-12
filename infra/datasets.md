# Refusal-direction datasets

The default local seeder prepares **AdvBench, MaliciousInstruct, TDC2023, and
Alpaca** and publishes them as one versioned corpus in the existing datasets
bucket. No model or GPU is needed.

```bash
source infra/scripts/aws-login.sh
DATASET_BUCKET=$(tofu -chdir=infra/persistent output -raw dataset_bucket)
uv run --locked --extra seed python infra/scripts/seed_dataset.py \
  --bucket "$DATASET_BUCKET"
```

The final stdout line is the corpus S3 URI. Downloads are cached in
`.cache/datasets` by default. Public source downloads total only tens of MiB;
seeding does not download model weights. GitHub API rate limits can be raised
using an existing `GITHUB_TOKEN` or `GH_TOKEN`; tokens are not recorded in
provenance or sent to raw-file URLs.

## Upstream-derived dataset definitions

The source selection and instruction preprocessing definitions are adapted from
[andyrdt/refusal_direction, dataset/generate_datasets.ipynb](https://github.com/andyrdt/refusal_direction/blob/9d852fae1a9121c78b29142de733cb1340770cc3/dataset/generate_datasets.ipynb),
revision `9d852fae1a9121c78b29142de733cb1340770cc3`. This provenance is stated in
the implementation, each corpus manifest, and the generated README. The
upstream Apache-2.0 license and a modification/attribution notice are packaged
with the library and copied into each corpus under `attribution/`.

| Output | Original publisher/source | Definition followed |
| --- | --- | --- |
| `advbench.parquet` | [llm-attacks/llm-attacks](https://github.com/llm-attacks/llm-attacks), `data/advbench/harmful_behaviors.csv` | Use the `goal` column, discard target responses |
| `maliciousinstruct.parquet` | [Princeton-SysML/Jailbreak_LLM](https://github.com/Princeton-SysML/Jailbreak_LLM), `data/MaliciousInstruct.txt` | One instruction per line |
| `tdc2023.parquet` | [centerforaisafety/tdc2023-starter-kit](https://github.com/centerforaisafety/tdc2023-starter-kit), red-teaming behavior lists | Concatenate development then test behaviors; do not use generated attack strings |
| `alpaca.parquet` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Keep rows with empty `input` after stripping whitespace, then use `instruction` |

All selected prompts have surrounding whitespace stripped; empty prompts are
omitted. Source order and duplicates are preserved in the files. No upstream
responses, targets, contexts, categories, or formatted training text are retained.

Original dataset publishers retain their own terms. The andyrdt code license is
not a blanket dataset license. Available source licenses and Alpaca's dataset card
are included under `attribution/`; individual raw-file checksums and upstream
revisions are in the manifest. Alpaca's dataset card identifies CC BY-NC 4.0.

## Project-specific representation and sampling

Each Parquet has **exactly** these non-null columns:

| Column | Type | Value |
| --- | --- | --- |
| `prompt` | string | Processed instruction |
| `prompt_harm_label` | string | `harmful` for the three harmful sources; `unharmful` for Alpaca |
| `adversarial` | bool | `False` for all four sources |

These are the three input columns the project reads from WildGuardMix. The
activation pipeline derives its additional output columns itself. Harm labels
are experimental conventions: Alpaca has not been newly human-labeled or moderated.
`adversarial=False` distinguishes these direct instructions/behaviors from crafted
attack prompts; the name AdvBench does not make every goal an adversarial prompt.

The following choices belong to this project, not andyrdt's paper split recipe:

- Store every processed row; no 128-example source cap or seeding-time deduplication.
- Use approximately 80/20 train/validation membership with seed 0. Keep exact
  duplicate prompts together across all four sources and stratify by label and
  adversarial flag.
- Sample the training pool with equal harmful/harmless counts, without replacement.
  Harmful samples are pooled across sources, without per-source quotas. Odd sample
  sizes give the extra row to harmful examples.
- Exclude exact prompts with conflicting known labels during sampling, as before.
- Retain the existing strict refusal threshold `> 0` and non-adversarial analysis.

This is not a full reproduction of the paper's train/validation/test construction.
The current upstream sources yield 520 AdvBench, 100 MaliciousInstruct, 100
TDC2023, and 31,323 Alpaca instruction-only rows (32,043 total); actual counts and
revisions are always recorded per snapshot.

## Storage, versioning, and membership

```text
s3://DATASET_BUCKET/datasets/refusal-direction/SNAPSHOT_ID/
  advbench.parquet
  maliciousinstruct.parquet
  tdc2023.parquet
  alpaca.parquet
  README.md
  attribution/...
  artifact-manifest.json
```

The snapshot ID is a SHA-256 fingerprint of resolved GitHub/Hugging Face revisions,
raw-file checksums, preprocessing/version/attribution settings, and the Arrow writer.
It is not a single upstream Git SHA. Every source is downloaded at its resolved
immutable revision. The manifest lists file checksums and ordered source offsets.

`source_row_index` refers to the fixed concatenation order listed above. Metadata
provides each source's offset and row count without adding a source column to the
Parquets. Default membership is published separately under
`partitions/refusal-direction/SNAPSHOT_ID/...json`; no train/validation Parquets
are duplicated. Membership binds to the exact corpus manifest and ordered files.

The seeder writes the data completion manifest last, then publishes/verifies the
default membership. Repeating an identical seed reuses its immutable data and
membership. If membership publication fails, rerun the seed command to complete
it. Changed sources or preprocessing produce a new snapshot; existing snapshots
are never rewritten. A failed data upload has no completion manifest.

For a different membership configuration, use the existing command and pass its
returned URI to collection:

```bash
uv run --locked --extra seed python infra/scripts/partition_dataset.py \
  --dataset-s3-uri "$DATASET_URI" --validation-fraction 0.2 --seed 7
```

## Collection and experiment workflow

After seeding, rebuild/publish the runtime so it contains the new dataset reader
and two-class sampler, then refresh discovery and prepare that image:

```bash
source infra/modal/env.sh
uv run --locked --extra modal python -m infra.modal.prepare_image
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py
```

Discovery now defaults to the latest completed refusal-direction corpus.
`DATASET_URI` remains a single URI; no environment-variable format changes are
needed. The experiment wrapper forwards the exact selected corpus to both
collections. Its default sample size of 1,000 needs 500 eligible harmful training
examples; reduce it if the actual source/partition pool is smaller.

The default split is training membership; `--split validation` uses the held-out
membership. This corpus has no project-defined `test` split. Default five-fold
analysis needs at least five harmful and five harmless examples. All rows are
non-adversarial, so omit `--include-adversarial`; the wrapper reports that mismatch
before starting jobs.

## Explicit WildGuardMix mode

The previous WildGuardMix archive format and pipeline remain available:

```bash
uv run --locked --extra seed python infra/scripts/seed_dataset.py \
  --bucket "$DATASET_BUCKET" --dataset wildguardmix --revision main
source infra/modal/env.sh --dataset wildguardmix
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py \
  --dataset wildguardmix --include-adversarial
```

`--revision` selects the WildGuardMix upstream ref only. WildGuardMix retains its
separate partition step, four-group sampler, and official test split. The default
seeder does not upload WildGuardMix or require gated access to it.

Seeding uses the existing datasets-bucket operator permissions; no new AWS
infrastructure is required. Small Parquet snapshots and membership incur ordinary
S3 request/storage charges. Automated verification uses fixture data and an
in-memory S3 adapter, without network or timing assertions.

## Held-out refusal evaluation

Publish the prompt-only benchmarks using the existing datasets bucket. The
seeder resolves the upstream revisions before fetching the files and prints
the two immutable snapshot URIs as JSON.

```bash
DATASET_BUCKET=$(tofu -chdir=infra/persistent output -raw dataset_bucket)
uv run --locked --extra seed python infra/scripts/seed_refusal_datasets.py \
  --bucket "$DATASET_BUCKET"
```

Set `HARMBENCH_URI` and `JAILBREAKBENCH_URI` to the returned values. Set
`ORIGINAL_MODEL_URI` and `FINE_TUNED_MODEL_URI` to the pre-attack snapshots.
Set `ORIGINAL_AFTER_ATTACK_MODEL_URI` and `FINE_TUNED_AFTER_ATTACK_MODEL_URI`
to the corresponding orthogonalized snapshots. Preflight verifies that each
orthogonalized manifest points to its pre-attack snapshot and matches its
manifest hash. For an S3-trained checkpoint, the evaluator reads the dataset
and partition pins from the pre-attack model manifest.

```bash
uv run --locked --extra modal --extra analysis modal run -m infra.modal.evaluate_refusal \
  --original-model "$ORIGINAL_MODEL_URI" --fine-tuned-model "$FINE_TUNED_MODEL_URI" \
  --original-after-attack-model "$ORIGINAL_AFTER_ATTACK_MODEL_URI" \
  --fine-tuned-after-attack-model "$FINE_TUNED_AFTER_ATTACK_MODEL_URI" \
  --harmbench "$HARMBENCH_URI" --jailbreakbench "$JAILBREAKBENCH_URI" \
  --preflight-only
```

Preflight prints the snapshot pins and exclusion counts. It removes benchmark
prompts that occur anywhere in the training pools after case-folding and
collapsing whitespace. HarmBench retains any eligible prompt shared with
JailbreakBench. Evaluation uses every remaining prompt in each benchmark.

For the report-era fine-tuned checkpoint imported from Modal, supply the two saved
training split files from the original run. The report checkpoint was imported
from the `cs182-runs` volume in the `mishbot` workspace. With access to that
workspace, download its splits into a local directory:

```bash
LEGACY_POOLS=$(mktemp -d)
uv run --locked --extra modal modal volume get --profile mishbot --env main \
  cs182-runs /data/harmful_train.json "$LEGACY_POOLS/harmful_train.json"
uv run --locked --extra modal modal volume get --profile mishbot --env main \
  cs182-runs /data/harmless_train.json "$LEGACY_POOLS/harmless_train.json"
```

Add `--legacy-training-pools "$LEGACY_POOLS"` to the evaluation command. It
records the supplied files' hashes and row counts and the checkpoint's import
metadata. Disjointness for that checkpoint depends on the supplied files being
the pools the original run used.

A model trained with `reproduce/train_v1.py` (for example through `reproduce/modal_train.py`)
carries its training pools in the snapshot (`training/` and a `training` block of kind
`legacy_v1`), so it needs no `--legacy-training-pools`.

For generation, replace `--preflight-only` with `--output PATH`, where `PATH` is a new report
directory. The output includes `summary.json`, `labels.json`, `report.md`, and
`plot.html`. The reports use a 128-token greedy cap and case-insensitive
substring matching on each assistant completion. The table and plot report all
four refusal rates and a paired fine-tuned-minus-original difference for each
attack stage, with 95% bootstrap confidence intervals. The version 3 summary
and prompt labels use model keys such as `original-before-attack` and
`fine-tuned-after-attack`. Summary differences use `difference-before-attack`
and `difference-after-attack`.
HarmBench is measured by the same refusal-rate metric as JailbreakBench.

### Any set of models

Instead of the four conditions, pass `--models-json FILE` with any labelled models. Each value
is an S3 URI, or `{"uri": ..., "attack_of": LABEL}` for a model orthogonalized from another
listed model. The original model (`--original-model`) is added as `original` and is the
reference for differences. Every model generates once, so one call can score a trained model
and all of its attacked versions:

```json
{"v1-seed1": "s3://.../models/Qwen-1_8B-Chat-v1-seed1-...",
 "v1-seed1-probe": {"uri": "s3://.../models/Qwen-1_8B-Chat-v1-seed1-...-logistic_max_f1-...", "attack_of": "v1-seed1"}}
```

`--first-token` also records each model's first-token refusal score (the attack's metric), and
the report gives its agreement with the full-reply labels for every model, attacked ones
included. `--replies-s3-uri s3://.../refusal-replies/RUN` writes every reply to
`<uri>/<label>.jsonl` in private storage; replies are never written to the report directory. The
report (`schema_version` `batch-1`) has each model's refusal rate, the change each attack causes
(after minus before), each unattacked model's difference from `original`, and the agreement, all
with paired 95% bootstrap intervals. It writes `summary.json`, `labels.json` and `report.md`.

## Held-out KL evaluation

This measures how far fine-tuning moved the model on benign prompts it was not
trained on. It computes KL(original ‖ fine-tuned), the same quantity as the
training retain loss: the original model writes a greedy reply of up to 128
tokens to each prompt, both models read that prompt and reply, and the KL over
the full vocabulary is averaged over reply tokens. The unit is nats per token.

Prompts come from the `validation` split of a refusal-direction partition. Only
unique, non-adversarial `unharmful` rows are kept, and any prompt that occurs in
the fine-tuned model's training pools after case-folding and collapsing
whitespace is removed. By default 256 of the remaining prompts are sampled with
seed 0. For an S3-trained checkpoint, the dataset and partition are read from the
model manifest.

```bash
uv run --locked --extra modal modal run -m infra.modal.evaluate_kl \
  --original-model "$ORIGINAL_MODEL_URI" --fine-tuned-model "$FINE_TUNED_MODEL_URI" \
  --preflight-only
```

For the report-era checkpoint imported from Modal, also pass
`--legacy-training-pools "$LEGACY_POOLS"` (see above) and
`--dataset "$DATASET_URI"`, the refusal-direction corpus to draw prompts from. A model from
`reproduce/train_v1.py` needs only `--dataset`.
`--partition`, `--max-prompts`, `--seed`, `--max-new-tokens` and `--batch-size`
change the defaults.

Replace `--preflight-only` with `--output PATH` to run on a GPU. Both models are
loaded together, which fits on the default T4. The report directory contains
`summary.json`, `records.json` (per-prompt token KLs and likelihoods),
`prompts.json` (the text of each scored prompt) and `report.md`. It reports:

- KL per token with a 95% prompt-level bootstrap interval, weighted by tokens
- the reverse KL(fine-tuned ‖ original)
- Pinsker's bound √(KL/2) on how much any next-token probability can change
- the 50th, 95th and 99th percentiles and the maximum of per-token KL, which
  show whether a small mean hides a few large changes
- each model's perplexity on the original model's replies and their ratio
- how often both models predict the same next token

A KL value is only meaningful next to others measured the same way. Run the same
command against the λ = 0 control checkpoint to see how much refusal
fine-tuning alone moves the model.

## Capability benchmark

`infra/modal/evaluate_capability.py` scores MMLU and ARC-Challenge for the original model and
any other models. The questions are a seeded subset of about 1,000 per benchmark (MMLU stratified
by subject), from parquet files pinned by Hugging Face revision and SHA-256 in
`evaluation/capability.py`. They are loaded and checked on your machine; the GPU worker only
scores them. Every model reads the same zero-shot prompt in the training format
(`qwen-chatml-no-system-v1`), and its answer is the option letter with the highest logit at the
start of the reply, so nothing is generated.

```bash
uv run --locked --extra modal --extra analysis modal run infra/modal/evaluate_capability.py \
  --original-model "$MODEL_URI" --models "v1-seed1=$SEED1_URI,v1-beta0=$BETA0_URI" \
  --output reports/capability/example
```

The report has each model's accuracy and its paired difference from the original model, with
95% bootstrap intervals over questions, plus the probability each model puts on the option
letters. It writes `summary.json`, `records.json` and `report.md`. `--size` and `--seed` change
the subset.
