#!/bin/bash
# NLLB full fine-tuning (all weights). NLLB needs FLORES-200 codes (or names it knows, e.g. "Iraqi Arabic").
source "$(dirname "$0")/common.sh"
$TM train --model "$NLLB" --finetune full \
  --train $D/train.tsv --src-lang $SRC_CODE --tgt-lang $TGT_CODE \
  --steps 200 --batch-size 8 --lr 1e-5 --warmup-steps 20 \
  --save-steps 100,200 --checkpoint-every 50 --save-trainer-state last \
  --output-dir $OUT/nllb_full --resume
# --save-trainer-state last: snapshots hold weights only; last/ holds the optimiser state for resuming.
