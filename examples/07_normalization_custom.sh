#!/bin/bash
# Modifying, extending and disabling the normalisation pipeline.
#   default                     moses-punct,strip-nonprintable,nfkc
#   default,+arabic-light       add a built-in step (removes Arabic diacritics and tatweel)
#   default,-moses-punct        remove a step
#   default,my_norm:unify_alef  add your own Python function (module:function, str -> str)
#   none                        disable
source "$(dirname "$0")/common.sh"
export PYTHONPATH=examples${PYTHONPATH:+:$PYTHONPATH}
for spec in default "default,+arabic-light" "default,-moses-punct" "default,my_norm:unify_alef" none; do
  $TM infer --model "$NLLB" --input $D/dev.ar --show-normalization 2 --normalize "$spec"
done
# Train with different pipelines per side: Arabic diacritics removed and alef unified on the source only,
# the default pipeline on the target. The pipelines are saved in tune_mt.json and reused by `tune-mt infer`.
$TM train --model "$NLLB" --finetune lora --train $D/train.tsv --src-lang $SRC_CODE --tgt-lang $TGT_CODE \
  --normalize-src "default,+arabic-light,my_norm:unify_alef" --normalize-tgt default \
  --steps 50 --batch-size 8 --output-dir $OUT/nllb_customnorm --overwrite
# From Python:  import tune_mt as tm
#   @tm.normalize.register("fix-ya")
#   def fix_ya(s): return s.replace("ى", "ي")
#   tm.normalize.Pipeline.parse("default,fix-ya")("...")
