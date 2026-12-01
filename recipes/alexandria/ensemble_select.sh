#!/bin/bash
# Choose the systems to combine by MBR with greedy forward selection on devsmall (Caruana et al., 2004), then
# apply the chosen ensemble to the test set. Every step is scored on devsmall and on test: the selection curve.
#   recipes/alexandria/ensemble_select.sh [tune-mt mbr-select options, e.g. --max-size 30 --no-replacement]
# Pool: every decoded fine-tuned system (its selected checkpoint) and, if `sample_mbr.sh NAME N devsmall` and
# `sample_mbr.sh NAME N` were both run, its samples. Writes $OUT/test.mbr-select.en and $RUNS/mbr_select.{tsv,json}.
set -euo pipefail
. "$(dirname "$0")/common.sh"
pool=$OUT/mbr_select.pool.tsv
: > "$pool"
for name in $(all_names); do
  [ -s "$OUT/test.$name.en" ] && [ -s "$OUT/$name.selected" ] || continue
  dev=$OUT/devsmall.$name.$(basename "$(cat "$OUT/$name.selected")").en
  [ -s "$dev" ] || die "$dev is missing; run decode.sh $name"
  printf '%s\t%s\t%s\n' "$name" "$dev" "$OUT/test.$name.en" >> "$pool"
  for d in "$OUT"/samples/devsmall."$name".en.s*; do
    k=${d##*.}; t=$OUT/samples/test.$name.en.$k
    [ -s "$d" ] && [ -s "$t" ] && printf '%s\t%s\t%s\n' "$name.$k" "$d" "$t" >> "$pool"
  done
done
[ "$(wc -l < "$pool")" -ge 2 ] || die "need at least 2 decoded systems"
echo "pool: $(cut -f1 "$pool" | tr '\n' ' ')"
$TM mbr-select --hyp-list "$pool" --ref "$DATA/devsmall.en" --test-ref "$DATA/test.en" \
  --utility "$MBR_UTILITY" --metric chrf++ --out "$OUT/test.mbr-select.en" \
  --curve "$RUNS/mbr_select.tsv" --report "$RUNS/mbr_select.json" "$@"
