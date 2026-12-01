#!/bin/bash
# MBR decoding for one model: N sampled translations per line plus the greedy one, then MBR selection with
# $MBR_UTILITY (default chrF++).
#   recipes/alexandria/sample_mbr.sh gemma3-27b [N=8] [SPLIT=test]
# SPLIT=devsmall samples the dev subset as well, so that ensemble_select.sh can use the samples as ensemble members.
set -euo pipefail
. "$(dirname "$0")/common.sh"
name=${1:?usage: sample_mbr.sh NAME [N] [SPLIT]}; n=${2:-8}; split=${3:-test}
ck=$(cat "$OUT/$name.selected" 2>/dev/null) || die "run decode.sh $name first"
case $split in
  test) greedy=$OUT/test.$name.en ;;
  devsmall) greedy=$OUT/devsmall.$name.$(basename "$ck").en ;;
  *) die "SPLIT must be test or devsmall" ;;
esac
is_nllb "$name" && ctx=() || ctx=(--group-file "$DATA/$split.groups")
$TM infer --model "$ck" --input "$DATA/$split.ar" "${ctx[@]}" --output "$OUT/samples/$split.$name.en" \
  --decoding sample --num-samples "$n" --if-exists skip
$TM mbr --utility "$MBR_UTILITY" --out "$OUT/$split.$name.mbr$n.en" --hyp "greedy=$greedy" \
  --hyp-glob "$OUT/samples/$split.$name.en.s*" --report "$OUT/$split.$name.mbr$n.json" --ref "$DATA/$split.en"
