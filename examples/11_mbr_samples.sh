#!/bin/bash
# Sample-based MBR: N epsilon samples from one model, then MBR over the samples.
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-$OUT/llm/checkpoint-100}
$TM infer --model $MODEL --input $D/dev.ar --output $OUT/samples.en --src-lang "$SRC" --tgt-lang "$TGT" \
  --decoding sample --num-samples 8 --epsilon 0.02 --context-size 3 --group-file $D/dev.groups \
  --if-exists overwrite
$TM mbr --out $OUT/samples.mbr.en --hyp-glob "$OUT/samples.en.s*" --utility chrf++ --ref $D/dev.en
