#!/bin/bash
# Pick the best checkpoint of a run on devsmall (chrF++), then translate the public test set with it.
#   recipes/alexandria/decode.sh gemma3-12b
# Candidates: every checkpoint-<step>/ and avg-*/ of the run. Language pair, prompt, context size and
# normalisation come from each checkpoint's tune_mt.json; only the conversation ids are given here.
set -euo pipefail
. "$(dirname "$0")/common.sh"
name=${1:?usage: decode.sh NAME}; shift
run=$RUNS/$name
[ -f "$run/tune_mt.json" ] || die "$run has no finished run; train it first"
is_nllb "$name" && ctx=() || ctx=(--group-file "$DATA/devsmall.groups")
hyps=()
for ck in "$run"/checkpoint-* "$run"/avg-*; do
  [ -f "$ck/tune_mt.json" ] || continue
  tag=$(basename "$ck")
  $TM infer --model "$ck" --input "$DATA/devsmall.ar" "${ctx[@]}" --output "$OUT/devsmall.$name.$tag.en" \
    --if-exists skip "$@"
  hyps+=(--hyp "$tag=$OUT/devsmall.$name.$tag.en")
done
[ ${#hyps[@]} -gt 0 ] || die "no checkpoints in $run"
$TM score "${hyps[@]}" --ref "$DATA/devsmall.en" --format json > "$OUT/devsmall.$name.json"
$TM score "${hyps[@]}" --ref "$DATA/devsmall.en"
best=$($PY -c "import json,sys; r=json.load(open(sys.argv[1]))['systems']
print(max(r, key=lambda s: r[s]['all']['chrf++']['score']))" "$OUT/devsmall.$name.json")
echo "$run/$best" > "$OUT/$name.selected"
echo "$name: selected $best on devsmall"
is_nllb "$name" && ctx=() || ctx=(--group-file "$DATA/test.groups")
$TM infer --model "$run/$best" --input "$DATA/test.ar" "${ctx[@]}" --output "$OUT/test.$name.en" \
  --ref "$DATA/test.en" --if-exists skip "$@"
