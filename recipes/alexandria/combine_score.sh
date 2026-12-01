#!/bin/bash
# MBR over the fine-tuned systems, and over systems + samples if sample_mbr.sh was run. Then one table with every
# system on the public test set: overall, seen vs unseen dialects, and per country, with paired bootstrap against
# the first MBR combination.
#   recipes/alexandria/combine_score.sh            -> $RUNS/results.md, $RUNS/results.json
set -euo pipefail
. "$(dirname "$0")/common.sh"
sys=()
for name in $(all_names); do
  [ -s "$OUT/test.$name.en" ] && sys+=(--hyp "$name=$OUT/test.$name.en")
done
[ ${#sys[@]} -ge 3 ] || die "MBR needs at least 3 decoded systems (found ${#sys[@]})"
$TM mbr --utility "$MBR_UTILITY" --out "$OUT/test.mbr-systems.en" "${sys[@]}" --report "$OUT/test.mbr-systems.json"
all=(--hyp "mbr-systems=$OUT/test.mbr-systems.en" "${sys[@]}")
# if sample_mbr.sh was run, also combine the systems with the samples (more candidates and more evidence)
if compgen -G "$OUT/samples/test.*.en.s*" > /dev/null; then
  $TM mbr --utility "$MBR_UTILITY" --out "$OUT/test.mbr-systems-samples.en" "${sys[@]}" \
    --hyp-glob "$OUT/samples/test.*.en.s*" --report "$OUT/test.mbr-systems-samples.json"
  all=(--hyp "mbr-systems-samples=$OUT/test.mbr-systems-samples.en" "${all[@]}")
fi
[ -s "$OUT/test.mbr-select.en" ] && all+=(--hyp "mbr-select=$OUT/test.mbr-select.en")   # ensemble_select.sh
for f in "$OUT"/test.*.mbr*.en "$OUT"/test.zeroshot.*.en; do
  [ -s "$f" ] || continue
  b=$(basename "$f" .en); all+=(--hyp "${b#test.}=$f")
done
subs=()
for f in "$DATA"/subsets/test.*; do subs+=(--subset "$(basename "$f" | cut -d. -f2)=$f"); done
$TM score "${all[@]}" --ref "$DATA/test.en" "${subs[@]}" --paired-bs 1000 --format json > "$RUNS/results.json"
$PY "$HERE/report.py" "$RUNS/results.json" > "$RUNS/results.md"
cat "$RUNS/results.md"
