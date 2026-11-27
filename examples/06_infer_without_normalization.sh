#!/bin/bash
# Text normalisation is ON by default (moses-punct, strip-nonprintable, nfkc) and is stored with the checkpoint,
# so inference applies the same pipeline as training. This shows what it does and how to switch it off.
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-$OUT/nllb_lora/checkpoint-200}     # from 04_finetune_nllb_lora.sh
# 1. see which input lines the pipeline changes (no model is loaded)
$TM infer --model $MODEL --input $D/dev.ar --show-normalization 5
# 2. default: the checkpoint's pipeline
$TM infer --model $MODEL --input $D/dev.ar --output $OUT/dev.norm.en --src-lang $SRC_CODE --tgt-lang $TGT_CODE \
  --if-exists overwrite
# 3. disabled at inference: tune-mt warns that the checkpoint was trained with normalisation
$TM infer --model $MODEL --input $D/dev.ar --output $OUT/dev.nonorm.en --src-lang $SRC_CODE --tgt-lang $TGT_CODE \
  --normalize none --if-exists overwrite
$TM score --hyp normalized=$OUT/dev.norm.en --hyp none=$OUT/dev.nonorm.en --ref $D/dev.en
