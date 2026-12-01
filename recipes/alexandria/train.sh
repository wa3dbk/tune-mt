#!/bin/bash
# Fine-tune one model of models.tsv on Alexandria (dialect -> English).
#   recipes/alexandria/train.sh gemma3-12b [extra tune-mt train options]
# Safe to re-run: --resume continues an interrupted run, and extends or skips a finished one.
set -euo pipefail
. "$(dirname "$0")/common.sh"
name=${1:?usage: train.sh NAME [options]}; shift
model=$(model_of "$name"); [ -n "$model" ] || die "unknown model '$name' (see models.tsv)"
# shellcheck disable=SC2046
$TM train --config "$HERE/configs/data.yaml" $(opts_of "$name") --model "$model" \
  --train "$DATA/train.tsv" --output-dir "$RUNS/$name" --resume "$@"
