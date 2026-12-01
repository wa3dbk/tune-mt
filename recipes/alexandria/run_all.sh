#!/bin/bash
# The whole recipe on one GPU, step by step. Every step skips work that is already done, so the script can be
# re-run after an interruption. On a cluster, run the steps as separate jobs instead (one per model).
#   bash recipes/alexandria/run_all.sh                 # all models of models.tsv
#   MODELS="gemma3-12b nllb-1.3b-full" bash recipes/alexandria/run_all.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
MODELS=${MODELS:-$(all_names)}
MBR_MODEL=${MBR_MODEL:-}           # model for sampling + MBR; default: best fine-tuned model on devsmall
[ -s "$DATA/train.tsv" ] || $PY "$HERE/prepare_data.py" --out "$DATA"
for m in $MODELS; do
  "$HERE/train.sh" "$m"
  "$HERE/decode.sh" "$m"
  "$HERE/zero_shot.sh" "$m"
done
if [ -z "$MBR_MODEL" ]; then
  MBR_MODEL=$($PY - "$OUT" $MODELS <<'PYEOF'
import json, sys
out, names = sys.argv[1], sys.argv[2:]
best = {}
for n in names:
    r = json.load(open(f"{out}/devsmall.{n}.json"))["systems"]
    best[n] = max(v["all"]["chrf++"]["score"] for v in r.values())
print(max(best, key=best.get))
PYEOF
)
fi
"$HERE/sample_mbr.sh" "$MBR_MODEL" 8
"$HERE/sample_mbr.sh" "$MBR_MODEL" 8 devsmall
"$HERE/ensemble_select.sh" --max-size 40
"$HERE/combine_score.sh"
