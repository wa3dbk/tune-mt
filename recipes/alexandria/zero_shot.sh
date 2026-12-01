#!/bin/bash
# Translate the public test set with an LLM as is (no fine-tuning), with the same prompt and context as the
# fine-tuned models: the baseline that shows what fine-tuning adds. The output is named after the base model, so
# two runs of models.tsv with the same base model share it.
#   recipes/alexandria/zero_shot.sh qwen3-14b
set -euo pipefail
. "$(dirname "$0")/common.sh"
name=${1:?usage: zero_shot.sh NAME}; shift
model=$(model_of "$name"); [ -n "$model" ] || die "unknown model '$name'"
is_nllb "$name" && ctx=() || ctx=(--context-size 3 --group-file "$DATA/test.groups")
src=("--src-lang" "$SRC_LANG" "--tgt-lang" "$TGT_LANG")
is_nllb "$name" && src+=(--src-code arb_Arab --tgt-code eng_Latn)
$TM infer --model "$model" "${src[@]}" "${ctx[@]}" --input "$DATA/test.ar" \
  --output "$OUT/test.zeroshot.$(basename "$model").en" --ref "$DATA/test.en" --if-exists skip "$@"
