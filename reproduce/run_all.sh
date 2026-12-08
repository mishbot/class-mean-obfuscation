#!/usr/bin/env bash
# Reproduce Table 1 end to end on one Linux machine with an NVIDIA GPU:
# prompt sets and model, v1 fine-tuning, the attack on both models, and the table.
#
#   reproduce/run_all.sh [OUT]        default OUT: reproduce/out
#
# Finished steps are skipped when the script is rerun. To attack an existing fine-tuned
# model instead of training one, set FINE_TUNED_MODEL to its directory. V1_VENV sets where
# the training environment goes (default: OUT/venv-v1).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(mkdir -p "${1:-reproduce/out}" && cd "${1:-reproduce/out}" && pwd)"
REPRODUCE=(uv run --locked --extra runtime --extra analysis python reproduce/reproduce.py)

"${REPRODUCE[@]}" data --out "$OUT"

if [[ -n "${FINE_TUNED_MODEL:-}" ]]; then
  FINE_TUNED=(--model-dir "$FINE_TUNED_MODEL")
else
  FINE_TUNED=()
  V1_VENV="${V1_VENV:-$OUT/venv-v1}"
  if [[ ! -x "$V1_VENV/bin/python" ]]; then
    uv venv --python 3.11 "$V1_VENV"
  fi
  uv pip install --python "$V1_VENV/bin/python" -r reproduce/requirements-v1.txt
  "$V1_VENV/bin/python" reproduce/train_v1.py --out "$OUT"
fi

"${REPRODUCE[@]}" attack --out "$OUT" --label original
"${REPRODUCE[@]}" attack --out "$OUT" --label fine-tuned ${FINE_TUNED[@]+"${FINE_TUNED[@]}"}
"${REPRODUCE[@]}" table --out "$OUT"
