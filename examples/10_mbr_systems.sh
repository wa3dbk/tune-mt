#!/bin/bash
# MBR system combination: per line, pick the output that agrees most (sentence BLEU) with the other systems.
# Needs >= 3 systems; works best with systems from different model families.
source "$(dirname "$0")/common.sh"
$TM mbr --out $OUT/mbr.en \
  --hyp llm=$OUT/llm.ctx.en --hyp nllb=$OUT/nllb_lora.dev.en --hyp nllb_full=$OUT/nllb_full.dev.en \
  --utility bleu --report $OUT/mbr.report.json --ref $D/dev.en
