#!/bin/bash
# Context-aware decoding for LLMs: each line sees up to K previous lines of the same conversation.
#   --group-file: one conversation id per line (context never crosses conversations)
#   --need-file : 1 = translate, 0 = leave empty but still use the line as context
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:-$OUT/llm/checkpoint-100}            # from 01_finetune_llm_lora.sh
$TM infer --model $MODEL --input $D/dev.ar --output $OUT/llm.ctx.en \
  --src-lang "$SRC" --tgt-lang "$TGT" \
  --context-size 3 --group-file $D/dev.groups --need-file $D/dev.need \
  --ref $D/dev.en --ref $D/dev.en2 --if-exists overwrite
# The same from a TSV (source, groups and flags as columns):
#   tune-mt infer --model $MODEL --input dev.tsv --input-format tsv --src-col 0 --group-col 2 ...
