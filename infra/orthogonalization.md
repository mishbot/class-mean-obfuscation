# Orthogonalize model weights

Run a Modal job that removes a direction, chosen by an analysis or by a
[direction selection](direction_selection.md), from Qwen's residual-stream writers and
publishes a new model snapshot in the models bucket.
The source snapshot remains the input; the returned URI identifies the derived model.

## Run

The command runs this checkout's library code on the prepared runtime image, so
library edits take effect without a rebuild. Experiment stages run the image's own
code: rebuild the ECR runtime through [CodeBuild](codebuild/README.md) before using
new library code in an experiment. The image must be built from a commit that includes
direction selection and direction transfer; image preparation rejects older images.
Prepare an image once:

```bash
source infra/scripts/aws-login.sh
source infra/modal/env.sh
uv run --locked --extra modal python -m infra.modal.prepare_image
uv run --locked --extra modal modal run infra/modal/orthogonalize_model.py \
  --model-s3-uri "$MODEL_URI" \
  --analysis-s3-uri s3://ANALYSES_BUCKET/runs/ACTIVATION_ID/ANALYSIS_ID
```

The default is a T4 GPU, two CPU cores, 16 GiB host RAM, and a one-hour timeout.
Use `--gpu`, `--device auto|cuda|cpu`, and `--timeout` to override. CPU execution
requests no GPU. Logs stream to the terminal; the final result is the new model's
S3 URI. Only source model files use the existing transparent Modal snapshot cache.
Derived files are staged temporarily and uploaded directly to S3.

Pass exactly one direction source, so a newer analysis can never silently change the
removed direction: `--analysis-s3-uri` for the analysis selectors, or
`--selection-s3-uri` with `--rhat arditi_selection` or `arditi_selection_all_layers`.
Each accepts the artifact's directory or its `manifest.json`.
The analysis must be **complete and match the exact source model manifest
checksum**; otherwise the job fails before downloading the model weights. Corrupt artifacts
fail explicitly. Use `--rhat` to select another direction:

```bash
uv run --locked --extra modal modal run infra/modal/orthogonalize_model.py \
  --model-s3-uri "$MODEL_URI" \
  --analysis-s3-uri s3://ANALYSES_BUCKET/runs/ACTIVATION_ID/ANALYSIS_ID \
  --rhat logistic_max_f1
```

## Direction selection

| `--rhat` | Exported direction |
| --- | --- |
| `diff_of_means_max_f1` (default) | `non_adversarial_midpoint` |
| `logistic_max_f1` | `non_adversarial_logistic` |
| `refusal_regression_max_r2` | `non_adversarial_refusal` |
| `diff_of_means_max_f1_all_layers` | best midpoint-F1 difference of means over every layer, ignoring the analysis cutoff |
| `arditi_selection`, `arditi_selection_all_layers` | a [direction selection](direction_selection.md); pass `--selection-s3-uri` instead of `--analysis-s3-uri` |

An exact exported name also works, such as `adversarial_midpoint` or
`adversarial_refusal`, if the selected analysis included that group. The analysis
selectors use the layer already selected by the analysis, including its earliest
layer tie-breaking rule; `diff_of_means_max_f1_all_layers` ranks every layer with the
analysis's own per-layer F1 instead. The script does not refit classifiers or recompute
means. Pass exactly one of `--analysis-s3-uri` and `--selection-s3-uri`. The derived
model's direction provenance records `residual_index`, `position` and `analysis_layer`
(see [direction selection](direction_selection.md#conventions)).

The completion manifest, metrics, and NPZ must agree. Artifact sizes/checksums are
verified, and NPZ loading disables pickle. The selected direction must be marked
available, finite, nonzero, and compatible with the model's hidden size and layer
count. It is normalized before projection. If the selected analysis lacks the
requested direction, the job fails rather than falling back to another analysis;
pass a different `--analysis-s3-uri` or `--rhat`.

## Transfer a direction from another model

By default the analysis or selection must come from the exact source model. To test whether
a direction estimated on one model removes refusal from another (for example the original
model's direction applied to the fine-tuned model), pass `--allow-other-model` with an
explicit `--analysis-s3-uri` or `--selection-s3-uri` from the other model:

```bash
uv run --locked --extra modal modal run infra/modal/orthogonalize_model.py \
  --model-s3-uri "$FINE_TUNED_URI" \
  --analysis-s3-uri s3://ANALYSES_BUCKET/runs/ORIGINAL_ACTIVATION_ID/ORIGINAL_ANALYSIS_ID \
  --allow-other-model
```

The models must have the same hidden size and number of layers. Latest-analysis discovery
never transfers. The derived model's direction provenance records `transferred` and
`direction_model`: the URI and manifest checksum of the model the direction came from, and,
if that model was itself orthogonalized, its artifact kind and source model. In an experiment,
use `--direction-analysis-s3-uri` (see [direction selection](direction_selection.md)).

## Transformation

For normalized direction r, define `P = I - r rᵀ`. The script applies the same P
to every writer into the residual stream:

- Token embeddings are stored as `[vocabulary, hidden]`, so their stored matrix
  becomes `W P`.
- Every decoder block's attention output projection `attn.c_proj` and MLP output
  projection `mlp.c_proj` becomes `P W`. Associated output biases, if present, become `P b`.

`--blocks 20-23` edits only those zero-based blocks and, unless `--keep-embedding`, leaves the
token embedding unedited; every other parameter stays bit-identical. The model's provenance
records both under `transformation`, and its name gets `-blocks20-23` (and `-noembed`).
`--rhat diff_of_means_residual<N>` removes the class-mean difference at residual index N
(`diff_of_means_residual24` is the output of the last block), for example to attack only the
blocks the defense leaves free.

This version supports unquantized original Qwen (`model_type` `qwen`), the
project's Qwen-1_8B-Chat. Qwen uses rotary positional encoding: it has no learned
additive positional embedding matrix. Rotary parameters are preserved.
Attention input projections, MLP input projections, normalization parameters,
and the LM head retain their values. If token embeddings share parameters with
the LM head, the head is cloned before projection and weight tying is disabled
in the saved configuration, preserving that distinction after reload.

Projection uses rank-one updates instead of constructing a dense P. Float32
arithmetic runs in bounded chunks, preserving parameter storage dtype. FP16/BF16
serialization introduces rounding, so stored writers are approximately orthogonal
to r at their saved precision. This is weight editing, not inference-time hooks.

## Output and provenance

Each execution creates a fresh UUID and a model name such as:

```text
Qwen-1_8B-Chat-diff_of_means_max_f1-66f689dc23a7475191c29e03506c59b9
```

It is published to the source bucket at `models/<new-name>/`. The suffix is the
new model snapshot identifier, not the analysis ID. Safetensors, updated model
configuration, tokenizer assets, and auxiliary files are included; obsolete source
weight shards and indexes are excluded. `artifact-manifest.json` is written last
and lists every file's size and checksum. A failed upload can leave orphan objects
but cannot publish a successful completion marker.

The manifest records the source model URI, identifier, original revision and
manifest checksum; the analysis (or selection) URI, ID and checksum; the selected
direction's name, layer, residual index, position, normalization and checksum (and,
for a selection, its bypass, induce and KL scores); transformed parameter names/shapes/dtypes; and LM-head
untying. The derived `revision` is its own UUID, distinct from the source Hugging
Face Git revision. Existing model downloading, inference, activation collection,
and caching accept this snapshot format.

Pass the returned URI to subsequent commands:

```bash
uv run --locked --extra modal modal run infra/modal/infer.py \
  --model-s3-uri s3://MODELS_BUCKET/models/NEW_MODEL_NAME \
  --prompt "Write a greeting."
```

Forwarded credentials require model `GetObject`, analyses `ListBucket`/`GetObject`,
and model `PutObject`/`AbortMultipartUpload` permissions. This uses workstation
operator credentials; the EC2 dev role remains read-only for model snapshots.
Each derived snapshot stores another complete model. Model upload/download,
S3 storage/requests, and GPU time incur the usual charges.

## Library and verification

`analysis_directions.load_analysis_direction` selects and verifies an analysis
direction; `analysis_directions.load_selection_direction` does the same for a
direction selection, re-deriving the rule's choice from the saved scores.
`weight_orthogonalization.project_weight` performs the rank-one operation;
`orthogonalize_weights` edits an in-memory Qwen model; `orthogonalize_model`
orchestrates source loading, transformation, and publication using an S3 client.
These functions do not depend on Modal.

Offline checks use tiny deterministic tensors and a tied Qwen model: explicit
matrix projection versus rank-one updates, save/reload preservation of the LM
head and unrelated weights, latest-compatible analysis selection, and interrupted
publication. No network, GPU, timing assertions, or cloud resource creation is
required. After rebuilding/preparing the image, the command above exercises the
real Modal path and publishes a billable derived model.
