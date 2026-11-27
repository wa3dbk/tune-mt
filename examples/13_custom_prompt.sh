#!/bin/bash
# Train with your own prompt template; --show-prompt prints a fully rendered training example first.
source "$(dirname "$0")/common.sh"
ARGS=(--model "$LLM" --train $D/train.tsv --group-col 2 --src-lang "$SRC" --tgt-lang "$TGT"
      --prompt examples/13_custom_prompt.yaml --context-size 2)
$TM train "${ARGS[@]}" --output-dir $OUT/llm_prompt --show-prompt
$TM train "${ARGS[@]}" --output-dir $OUT/llm_prompt --steps 30 --grad-accum 4 --overwrite
# The template is stored in tune_mt.json: inference uses it automatically.
$TM infer --model $OUT/llm_prompt --input $D/dev.ar --output $OUT/llm_prompt.dev.en --context-size 2 \
  --group-file $D/dev.groups --if-exists overwrite
