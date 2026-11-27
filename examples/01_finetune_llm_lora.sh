#!/bin/bash
# QLoRA fine-tuning of an LLM with conversation context, keeping snapshots at 50/100 steps.
source "$(dirname "$0")/common.sh"
$TM train --model "$LLM" \
  --train $D/train.tsv --group-col 2 --train-flag-col 3 \
  --src-lang "$SRC" --tgt-lang "$TGT" \
  --context-size 3 --context-dynamic \
  --steps 100 --batch-size 2 --grad-accum 8 --lr 1e-4 \
  --save-steps 50,100 --checkpoint-every 25 \
  --output-dir $OUT/llm --resume
# --resume: continue if a previous attempt was interrupted, otherwise start fresh.
