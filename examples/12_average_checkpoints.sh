#!/bin/bash
# Checkpoint averaging (no GPU needed): LoRA adapters or full models of the same run.
source "$(dirname "$0")/common.sh"
$TM average $OUT/llm/checkpoint-50 $OUT/llm/checkpoint-100 --out $OUT/llm/avg-50-100
$TM average $OUT/nllb_full/checkpoint-100 $OUT/nllb_full/checkpoint-200 --out $OUT/nllb_full/avg --weights 0.3,0.7
# During training: --save-steps 250,500,750 --average-saves 250,500 writes avg-250-500/ at the end.
$TM infer --model $OUT/nllb_full/avg --input $D/dev.ar --output $OUT/nllb_full.dev.en \
  --src-lang $SRC_CODE --tgt-lang $TGT_CODE --ref $D/dev.en --if-exists overwrite
