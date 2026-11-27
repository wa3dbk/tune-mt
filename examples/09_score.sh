#!/bin/bash
# Scoring: several systems, two references, a subset, line exclusion, paired bootstrap significance.
source "$(dirname "$0")/common.sh"
seq 1 10 > $OUT/bank.lines                       # subset = lines 1-10 (or a file of 0/1 flags)
echo 3 > $OUT/exclude.lines                      # drop line 3 everywhere
$TM score --hyp ref2=$D/dev.en2 --hyp nllb=$OUT/nllb_lora.dev.en \
  --ref $D/dev.en --ref $D/dev.en2 \
  --metrics bleu,chrf++,ter --subset bank=$OUT/bank.lines --exclude-lines $OUT/exclude.lines \
  --paired-bs 1000
$TM score --hyp $OUT/nllb_lora.dev.en --ref $D/dev.en --format json > $OUT/scores.json
