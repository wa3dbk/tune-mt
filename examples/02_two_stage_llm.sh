#!/bin/bash
# Two-stage recipe: stage 1 on general + in-domain data (x4), stage 2 from a stage-1 checkpoint on in-domain (x2)
# + general replay, then average stage-2 snapshots. Here the toy file plays both roles.
source "$(dirname "$0")/common.sh"
$TM train --config recipe:llm-stage1 --model "$LLM" \
  --train $D/train.tsv --train $D/train.tsv*4 --group-col 2 \
  --src-lang "$SRC" --tgt-lang "$TGT" \
  --steps 60 --grad-accum 4 --save-steps 40,60 --output-dir $OUT/stage1 --resume
$TM train --config recipe:llm-stage2 --model "$LLM" --init-from $OUT/stage1/checkpoint-40 \
  --train $D/train.tsv*2 --train $D/train.tsv --group-col 2 \
  --src-lang "$SRC" --tgt-lang "$TGT" \
  --steps 30 --grad-accum 4 --save-steps 10,20,30 --average-saves 10,20 --output-dir $OUT/stage2 --resume
# -> $OUT/stage2/avg-10-20 is an averaged adapter usable with `tune-mt infer`.
