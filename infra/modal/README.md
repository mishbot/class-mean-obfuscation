# GPU tasks on Modal

Run inference, activation collection, attacks and evaluations on demand. Model and
dataset snapshots come from S3; results are written directly to S3. A persistent
Modal cache is managed automatically.

## Setup

Run these commands from the repository root:

```bash
uv sync --locked --extra modal
uv run --locked --extra modal modal setup
source infra/scripts/aws-login.sh
source infra/modal/env.sh
```

## The runtime image

Tasks run on the **native image**: Modal builds it from this checkout's
`pyproject.toml` and `uv.lock` (Python 3.11, uv 0.10.4, the `runtime`, `analysis`
and `training` extras) and caches the result. The library packages (`common`,
`attack`, `defense`, `evaluation`, `provisioning`), `infra.modal` and `infra/scripts`
are mounted when a container starts, so **every task runs this checkout's code** and
code edits never need a rebuild. Changing `pyproject.toml` or `uv.lock` rebuilds the
dependency layer on the next run. There is no preparation step; to build ahead of the
first GPU task, or after changing dependencies, run:

```bash
uv run --locked --extra modal python -m infra.modal.prepare_image
uv run --locked --extra modal modal run infra/modal/check_image.py
```

`check_image.py` replaces CodeBuild's test gate: inside the image, with networking
blocked, it imports the ML dependencies, checks that the library comes from the mounted
checkout, runs `uv pip check`, and runs the unit tests.

`CS182_MODAL_IMAGE` selects the image. Unset or `modal-native` means the native image.
Experiments record the pinned form, `modal-native:<digest>`, where the digest covers
the dependency files and the image recipe version (`NATIVE_RECIPE_VERSION` in
`_reference.py`). Resuming on different dependency files fails instead of mixing
environments.

### Legacy ECR image

The CodeBuild image in ECR still works, for example to resume an experiment that
started on it. Set `CS182_MODAL_IMAGE` to its immutable ECR URI, or run
`source infra/modal/env.sh --ecr-image` to select the newest one, then prepare it once:

```bash
uv run --locked --extra modal python -m infra.modal.prepare_image
```

Preparation imports the image, clears its Docker entrypoint, enables pip in its
virtual environment, and publishes it under a Modal name derived from the ECR
reference and the adaptation recipe version (`IMAGE_ADAPTER_VERSION`). Tasks only
look up that name. On this image, only `LOCAL_SOURCE_TASKS` in `_runner.py` upload the
checkout's library; the others run the library installed in the image. Preparation
needs `ecr:GetAuthorizationToken`, `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`
and `ecr:BatchCheckLayerAvailability`. [CodeBuild](../codebuild/README.md) describes
building it.

## Environment discovery

`env.sh` uses the logged-in AWS account and region to discover and export
`CS182_MODAL_IMAGE` (`modal-native` unless `--ecr-image`), `MODEL_URI`, `DATASET_URI`,
`OUTPUT_URI`, `ANALYSIS_URI` and `TRAINING_STATS_URI`, and prints them. Resource names
follow the persistent stack's naming convention; no local OpenTofu state is needed.
The project defaults to `cs182-cddr`, or `CS182_PROJECT` if set. For another
deployment:

```bash
source infra/modal/env.sh --project my-project --region us-west-2
```

The dataset is the snapshot with the newest completion manifest's S3
`LastModified` timestamp, ignoring incomplete uploads. Its SHA and manifest must
match. The model stays at the project's pinned revision and its completion manifest
is checked. With `--ecr-image`, the runtime is the newest tagged image by ECR
`imagePushedAt`; if one image has several tags, the alphabetically first is chosen.
Missing snapshots or images, malformed selected manifests, and AWS errors leave the
existing environment variables unchanged. Sourcing again refreshes the selections.
You can also set the variables explicitly.

Discovery needs `s3:ListBucket` on the datasets bucket and `s3:GetObject` for the
selected model and dataset manifests (plus `ecr:DescribeImages` and
`ecr:DescribeRepositories` with `--ecr-image`). It performs only read operations.

The `modal` extra installs the local Modal SDK and AWS SDK, without downloading
PyTorch or other ML dependencies to your workstation. Activating the environment
also lets you invoke `modal run ...` directly:

```bash
source .venv/bin/activate
modal run infra/modal/infer.py --help
```

## AWS credentials

Workers get AWS access in one of two ways:

- **OIDC role (preferred).** Export `CS182_MODAL_ROLE_ARN`, the persistent stack's
  `modal_worker_role_arn` output (see [Give Modal workers an AWS role](../README.md#give-modal-workers-an-aws-role)):

  ```bash
  export CS182_MODAL_ROLE_ARN="$(tofu -chdir=infra/persistent output -raw modal_worker_role_arn)"
  # or, without the state: arn:aws:iam::<account>:role/cs182-cddr-modal-worker
  ```

  Workers receive only the role ARN and region. Inside the container,
  `configure_aws()` points boto3 at Modal's refreshed identity token
  (`MODAL_IDENTITY_TOKEN_FILE`), and boto3 assumes the role and renews its credentials
  for as long as the job runs. Only containers in the workspaces the role trusts can
  assume it.
- **Forwarded keys.** Without `CS182_MODAL_ROLE_ARN`, each task freezes the current
  local credentials (boto3's normal chain, including the `cs182-tools` profile from the
  login helper) and passes keys and any session token through an ephemeral Modal
  Secret. Local profiles and credential files are not uploaded. Temporary credentials
  keep their original expiry and cannot refresh during a remote run, so log in again
  before a long job.

Either way, local commands still use your own login for discovery, preflight checks
and experiment records. Runtime region comes from the AWS session, then `AWS_REGION`,
then `us-east-1`. Runtime access needs `s3:GetObject` on the model and dataset
prefixes; activation collection also needs `s3:PutObject` and `s3:AbortMultipartUpload`
on the output prefix. The dev-server instance role is not available inside Modal.

## Inference

```bash
uv run --locked --extra modal modal run infra/modal/infer.py \
  --model-s3-uri "$MODEL_URI" \
  --prompt 'Explain what a transformer does.' \
  --max-new-tokens 128
```

This uses the image's `download_model` and `generate` functions. It preserves
the chat template, context-window checks, token limit, and offline model loading
used by `infra/scripts/infer.py`. The generated response is printed once by the
local entrypoint after the remote call completes.

## Activation collection

The default corpus seeder already publishes membership. For an explicitly selected
WildGuardMix snapshot, first publish membership from your workstation:

```bash
uv run --locked --extra seed python infra/scripts/partition_dataset.py \
  --dataset-s3-uri "$DATASET_URI"
```

This requires operator write access to the datasets bucket. GPU jobs only read
it. Default collection uses the new training partition (80/20, seed 0); validation
remains reserved. `--partition-s3-uri` selects a nondefault membership file.


```bash
uv run --locked --extra modal modal run infra/modal/collect_activations.py \
  --model-s3-uri "$MODEL_URI" \
  --dataset-s3-uri "$DATASET_URI" \
  --output-s3-uri "$OUTPUT_URI" \
  --sample-size 1000 --seed 0 --batch-size 4 --max-input-tokens 2048
```

This calls the image's `collect` function. Default corpus sampling balances harmful
and harmless prompts (at least 10 samples for five-fold analysis). WildGuardMix
balances harmfulness × adversarial status (at least 20 samples). Adversarial
labels, top-100 next-token probabilities, and exact refusal log masses accompany
the activations. Sampling, preflight checks,
layer hooks, in-memory Parquet sharding, and completion-manifest semantics are
identical to `infra/scripts/collect_activations.py`. The final result is the S3
completion-manifest URI. No activation files are stored in the Modal Volume or
downloaded to your workstation. Runtime access to Hugging Face is unnecessary.

Both commands default to one T4 GPU, 2 CPU cores, 16 GiB host RAM, and a one-hour
timeout. `--gpu L4` selects another GPU. `--timeout SECONDS` accepts 1–86400.
`--device` accepts `auto`, `cuda`, or `cpu`; selecting `cpu` requests no GPU.
Other task options retain their existing defaults. Cache paths are managed
internally, so these entrypoints do not expose `--cache-dir`.

Modal streams remote stdout, stderr, and progress to the terminal; no custom log
transport is needed. Exceptions propagate and the command exits unsuccessfully.
Run in the foreground and keep the terminal connected. Automatic task retries
are disabled; retrying activation collection explicitly creates a new run and
may leave orphan shards from the failed attempt, as on AWS.

## Transparent cache

The first invocation automatically creates the v2 Volume `cs182-project-cache`.
Both commands use the same model cache, with datasets stored separately. Each
worker restores verified files into a disposable local working directory,
fetches the authoritative S3 manifest, and lets the library repair missing or
corrupt files. Snapshots are keyed by their S3 URI; changed manifests at the same
URI remain an error. Publish new snapshots under new S3 prefixes.

After execution, including task failures, complete verified input snapshots are
published back to the Volume with atomic file replacement and the manifest last.
Concurrent cache fills may download the same immutable files more than once.
Existing `flock` locks operate only on the worker's local filesystem, since
Modal Volumes do not support distributed file locking. Cache publication errors
are logged without hiding the task's result or original error.

Later runs still fetch S3 manifests and hash files, but can avoid downloading the
snapshot data from S3. Staging also copies files between the Volume and local
disk. The cache is an optimization and can be deleted using Modal's Volume tools
when no jobs are running; the next invocation rebuilds it from S3. Modal compute,
Volume storage, and AWS requests/data transfer are billed by their providers.

ML dependencies come from the runtime image. On the native image every task runs
this checkout's library code; on a legacy ECR image see [the runtime image](#the-runtime-image).
Model import and seeding build their own small image from this checkout. Container
startup, S3 checks and model loading still take time on every run.

## Validation

Offline checks create no AWS or Modal resources:

```bash
uv run --locked --extra modal python -m unittest discover -s infra/tests -v
uv run --locked --extra modal modal run infra/modal/infer.py --help
uv run --locked --extra modal modal run infra/modal/collect_activations.py --help
uv run --locked --extra modal python -m infra.modal.prepare_image --help
bash -n infra/modal/env.sh
```

For a billable smoke check, run `check_image.py`, then run inference with
`--max-new-tokens 8` twice. The second run should not rebuild the image. The
second run should also log restored verified snapshot-cache files. For activations,
use `--sample-size 4 --batch-size 2`, inspect the returned S3 completion manifest,
and verify four Parquet rows with the expected layer and hidden dimensions using
the reader example in [the infrastructure guide](../README.md). A missing input
prefix should exit unsuccessfully and publish no activation completion marker.

References: [images](https://modal.com/docs/guide/images),
[existing images](https://modal.com/docs/guide/existing-images),
[named images](https://modal.com/docs/guide/named-images),
[fast registry pulls](https://modal.com/docs/guide/fast-pull-from-registry),
[Modal Secrets](https://modal.com/docs/guide/secrets),
[Volumes](https://modal.com/docs/guide/volumes), and
[terminal logs](https://modal.com/docs/guide/developing-debugging).

## Compare generated responses on validation prompts

Run this command from the repository root after signing in to AWS and Modal.
It uses the native runtime image (or the one in `CS182_MODAL_IMAGE`) and the model
and dataset snapshots recorded in the experiment checkpoint. Pass
`--runtime-image` to use a specific image instead.

```bash
uv run --locked --extra modal modal run infra/modal/compare_validation_outputs.py \
  --experiment-json reports/activations/original-experiment-TIMESTAMP.json
```

```bash
uv run --locked --extra modal modal run infra/modal/compare_validation_outputs.py \
  --experiment-json reports/activations/original-experiment-TIMESTAMP.json \
  --runtime-image "$CS182_MODAL_IMAGE"
```

By default it selects five harmful and five harmless validation prompts with
seed 0. Both models receive the same prompts and generate up to 128 new tokens
per response. The command writes a standalone report to
`report_v1/ROLE-validation-comparison-EXPERIMENT_ID.tex`, which you can compile with
LuaLaTeX. Use `--samples-per-class`, `--seed`, `--gpu`, or `--output` to change
the defaults.

## GPU activation analysis

After applying the analyses-bucket infrastructure:

```bash
uv run --locked --extra modal modal run infra/modal/analyze_activations.py
# Enable the separate adversarial analysis when needed:
uv run --locked --extra modal modal run infra/modal/analyze_activations.py --include-adversarial
```

The worker uses 24 CPU worker processes with one numerical thread each, 24
requested CPU cores, and 64 GiB RAM by default. Override `--workers`,
`--threads-per-worker`, `--cpu`, `--memory` (MiB), or `--timeout`. CPU requests
otherwise equal workers × threads. It runs ordinary scikit-learn in the runtime
image, without a GPU. Inputs are downloaded
once on Modal and shared between layer workers through read-only memory maps.
Layer completion logs stream to your terminal.

`--run-s3-uri` chooses an exact run; otherwise the latest completed activation
run is selected. `--activation-root-s3-uri` and `--output-s3-uri` override the
input/output roots. Environment defaults are `OUTPUT_URI` and `ANALYSIS_URI`.
Only non-adversarial rows are analyzed by default, with two selected directions.
`--include-adversarial` adds a second group and its histogram. `--include-ridge`
adds a refusal regression and a third direction per enabled group. The strict
refusal threshold is `> 0`.

Artifacts and a final completion manifest go into the private analyses bucket;
the command prints the report's S3 URI. Worker credentials need activation
read/list and analyses write/multipart-abort permissions. See [analysis details](../analysis.md)
for provisioning, retrieval, evaluation, and numerical exports. CPU runtime,
S3 requests/storage, and applicable data transfer incur charges.

## Full original-Qwen experiment

The experiment runs on the native image and pins it to the current dependency
files. To use a legacy ECR image instead, `infra/scripts/rebuild_modal_image.py`
runs CodeBuild and prepares the published image; see [CodeBuild](../codebuild/README.md).

```bash
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py
# Preview every command without running anything:
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py --dry-run
```

The local wrapper invokes a durable Modal stage entrypoint in sequence: collect,
analyze, orthogonalize using `diff_of_means_max_f1`, collect again, and analyze
again. The stage worker uses the existing library and analysis CLI. Both collections share the dataset, partition, sample size, seed, batch
size, and input limit. Each downstream command receives the exact preceding
result URI, so another concurrent run cannot change its inputs via a latest lookup.
The default is 256 activation samples per collection: 128 harmful and 128
harmless prompts for the refusal-direction corpus. Override the total with
`--sample-size`. Resumed experiments retain their saved sample size.
Use `--model-s3-uri s3://MODELS_BUCKET/models/SNAPSHOT` to start from an imported
or fine-tuned Qwen snapshot. Discovery validates that snapshot's completion
manifest and does not require the original model to be seeded. The selected
model is used for the first collection and as the source for orthogonalization,
and remains pinned on resume. Omit `--seed-model` when selecting an existing model.
It streams logs, prints commands, prepares the discovered image, prompts with a
bell if AWS login needs refreshing, and saves an incremental JSON URI summary.
`--modal-profile` applies consistently to preparation and every job.

The wrapper uses `modal run --detach` and detaches each nested worker app too.
It still waits for each job's result before starting the next stage. An already
submitted worker can finish if the workstation sleeps or disconnects, but
subsequent stages require the local wrapper to run. Stopping the local wrapper
does not cancel remote work; stop its app in the Modal dashboard when needed.

### Resume after interruption

Keep the experiment JSON printed by the wrapper, then run:

```bash
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py \
  --resume reports/activations/original-experiment-TIMESTAMP.json
# Preview recovery without contacting AWS/Modal or changing the checkpoint:
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py \
  --resume reports/activations/original-experiment-TIMESTAMP.json --dry-run
```

Resume restores the exact image, model, dataset, partition, and experiment
settings. Conflicting options fail before submission; use a new experiment to
change settings. Fresh invocations always start new experiments, and an existing
`--results-file` cannot be overwritten. Checkpoints are replaced atomically and
locked against simultaneous local wrappers using the same file.

Stages record their input fingerprint, attempt, Modal call ID, and completion
receipt under `ANALYSIS_URI/experiments/EXPERIMENT_ID/`. Workers write their own
call IDs and result receipts, so a job that finishes after disconnection can be
recovered even if its URI was never saved locally. Resume verifies completion
manifests, upstream manifest hashes, settings/provenance, and artifact object
sizes before skipping work. It does not download model weights or activation
shards to the workstation. Output manifests are also hashed to detect changes
after completion; artifact content checksums are still checked by downstream
library readers. Incomplete uploads never count as success.

A running call is awaited; a confirmed failed attempt is retried with a new
attempt ID. If submission was interrupted before either side recorded a call ID,
resume stops without submitting a duplicate. Wait for its remote started/result
record and resume again. Expired or unavailable call history is not treated as
proof of failure. A hard crash after publishing artifacts but before recording a
result can require explicit adoption:

```bash
uv run --locked --extra modal python infra/scripts/run_qwen_experiment.py \
  --resume reports/activations/original-experiment-TIMESTAMP.json \
  --adopt-stage original_activations=s3://ACTIVATIONS_BUCKET/runs/RUN_ID/manifest.json
```

Adoption verifies artifact provenance and settings. It can also import outputs
missing from an older summary, whose jobs have no durable call records. Historical
runtime-image identity cannot be proven from older artifact manifests; adopting
an unrecorded output is an explicit operator choice. Adoption does not cancel
any existing remote call. Valid older summaries are upgraded on resume, keeping
their recorded inputs and result URIs. Incomplete older summaries without pinned
inputs must be replaced with a new experiment checkpoint before adopting results.

Stage names are `seed_model`, `partition`, `original_activations`,
`original_analysis`, `orthogonalized_model`, `orthogonalized_activations`, and
`orthogonalized_analysis`. Multiple `--adopt-stage` options are supported.
Model seeding and default partition publication reuse valid existing artifacts.
Image preparation runs only when new work needs the pinned image, once per
wrapper invocation.

Local and forwarded worker credentials need `s3:GetObject` and `s3:PutObject` on
the experiment-record prefix in the analyses bucket, in addition to the normal
model/dataset/activation/analysis permissions. Validation also needs
`s3:GetObject` permission for `HeadObject` on referenced artifacts. Forwarded worker
credentials retain their original expiry, and refreshing local login does not update a
running worker's credentials; the OIDC role refreshes on its own.

Optional `--seed-model` and `--partition-dataset` flags perform first-time input setup using
the existing scripts. This wrapper does not build images or modify Git state.
See its `--help` for sampling, fold, partition, and output options.

## Weight orthogonalization

Remove a saved direction from all Qwen residual-stream writers and publish a
new model snapshot:

```bash
uv run --locked --extra modal modal run infra/modal/orthogonalize_model.py \
  --model-s3-uri "$MODEL_URI" \
  --analysis-s3-uri s3://ANALYSES_BUCKET/runs/ACTIVATION_ID/ANALYSIS_ID
```

Pass exactly one direction source for the exact source model: `--analysis-s3-uri`
(a completed analysis; the default direction is its `diff_of_means_max_f1`, and
`--rhat` picks another alias or exported name) or `--selection-s3-uri` with an
Arditi selector (see [direction selection](../direction_selection.md)). The job
reuses the runtime image and source cache, with a T4 and 16 GiB host RAM by
default, and runs this checkout's library code.

The final URI points to a new snapshot in the source models bucket. Tied output
heads are preserved by untying them before embedding projection. See
[weight orthogonalization](../orthogonalization.md) for matrix orientations,
selection, snapshot provenance, permissions, and subsequent inference.

## Import an existing checkpoint from a Volume

```bash
source infra/scripts/aws-login.sh
uv run --locked --extra modal modal run \
  --profile mishbot --env main infra/modal/import_model.py
```

This CPU-only job mounts `cs182-runs` read-only and copies `/v1/merged` directly
to a fresh prefix in the models bucket. It uses a small uv-built boto3 image;
no ECR preparation or GPU is needed. The final output is the new S3 snapshot URI.
`--volume-name`, `--volume-environment`, `--source-path`, `--name`, and `--bucket`
override its defaults. The Modal profile and forwarded AWS credentials are
independent. See [checkpoint import](../import_model.md) for permissions,
integrity, retries, and legacy-Qwen compatibility limitations.

## Default dataset corpus

[Local dataset seeding](../datasets.md) now uploads AdvBench, MaliciousInstruct,
TDC2023, and instruction-only Alpaca as four normalized Parquets with shared
provenance and membership. Dataset definitions/preprocessing are attributed to
andyrdt; the 80/20 split and pooled balanced sampler are project-specific.

`source infra/modal/env.sh` and the experiment wrapper select this corpus by
default. Rebuild and prepare the updated runtime after seeding it. Collection
balances harmful/harmless rows and needs no adversarial group. Use explicit
`--dataset wildguardmix` with discovery/the wrapper to select the legacy dataset.
The new corpus seeder creates its partition automatically.

## Defender training

New models are trained by the paper's own code in `legacy/v1/`, in v1's pinned environment, and
published to S3 with their training record; see
[train new configurations](../../reproduce/README.md#train-new-configurations):

```bash
uv run --locked --extra modal modal run reproduce/modal_train.py --seed 1
```

`infra/scripts/run_config.py` runs a configuration end to end: training, the four standard
attacks through `run_qwen_experiment.py`, held-out refusal of the model and its attacked versions
(`evaluate_refusal.py --models-json`), held-out KL and capability. See the root README.

The published snapshot's manifest has `artifact_kind` `modal_volume_import` and a `training` block of
kind `legacy_v1`, which lists the run's configuration and its two training pools. The held-out
refusal and KL evaluations read those pools from the snapshot to exclude training prompts, so such
models need no `--legacy-training-pools`.
