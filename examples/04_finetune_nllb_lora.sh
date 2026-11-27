#!/bin/bash
# NLLB with LoRA adapters: base weights frozen, small checkpoints. Then translate with the adapter.
source "$(dirname "$0")/common.sh"
$TM train --model "$NLLB" --finetune lora --lora-r 16 --lora-alpha 32 \
  --train $D/train.tsv --src-lang $SRC_CODE --tgt-lang $TGT_CODE \
  --steps 200 --batch-size 8 --lr 2e-4 --warmup-steps 20 --save-steps 100,200 \
  --output-dir $OUT/nllb_lora --resume
$TM infer --model $OUT/nllb_lora/checkpoint-200 --input $D/dev.ar --output $OUT/nllb_lora.dev.en \
  --src-lang $SRC_CODE --tgt-lang $TGT_CODE --ref $D/dev.en --if-exists overwrite
