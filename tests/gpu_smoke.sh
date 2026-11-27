#!/bin/bash
# End-to-end GPU smoke test of tune-mt on the toy data (examples/data).
#
#   LLM=unsloth/gemma-3-12b-it-unsloth-bnb-4bit NLLB=facebook/nllb-200-distilled-600M \
#   PY=/path/to/python tests/gpu_smoke.sh [OUTDIR]
#
# Covers: NLLB full fine-tune + exact resume + pre-emption (SIGTERM -> exit 75 -> resume), NLLB LoRA + averaging,
# LLM QLoRA with context + resume + averaging, context-aware inference with group/need files, sampling + MBR,
# scoring, the Python library, and the documented exit codes. Prints PASS/FAIL per check; exit 1 if any failed.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
TM="$PY -m tune_mt"
LLM=${LLM:-unsloth/gemma-3-12b-it-unsloth-bnb-4bit}
NLLB=${NLLB:-facebook/nllb-200-distilled-600M}
O=${1:-runs/smoke}
D=examples/data
rm -rf "$O"; mkdir -p "$O"
pass=0; fail=0
check() { local name=$1; shift; if "$@"; then echo "PASS $name"; pass=$((pass+1)); else echo "FAIL $name"; fail=$((fail+1)); fi; }
section() { echo; echo "=== $* ($(date +%H:%M:%S))"; }
nlines() { [ "$(wc -l < "$1")" -eq "$2" ]; }
# losses of steps FROM..TO in two jsonl logs agree within TOL (relative)
same_losses() {
  $PY - "$@" <<'EOF'
import json, sys
a, b, lo, hi, tol = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
la = {d["step"]: d["loss"] for d in map(json.loads, open(a))}
lb = {d["step"]: d["loss"] for d in map(json.loads, open(b))}
diffs = [abs(la[s] - lb[s]) / max(abs(la[s]), 1e-9) for s in range(lo, hi + 1)]
print("  steps %d-%d: A=%s" % (lo, hi, [round(la[s], 4) for s in range(lo, hi + 1)]))
print("  steps %d-%d: B=%s  max rel diff %.2e" % (lo, hi, [round(lb[s], 4) for s in range(lo, hi + 1)], max(diffs)))
sys.exit(0 if max(diffs) <= tol else 1)
EOF
}
COMMON_NLLB=(--model "$NLLB" --train $D/train.tsv --group-col 2 --train-flag-col 3 --src-lang acm_Arab --tgt-lang eng_Latn
             --batch-size 4 --log-every 1 --no-progress)

section "NLLB full fine-tune: 20 straight steps vs 10 + resume to 20"
$TM train "${COMMON_NLLB[@]}" --steps 20 --output-dir $O/nllb_a --save-trainer-state last --checkpoint-every 0
check "nllb full train" test -f $O/nllb_a/model.safetensors -o -f $O/nllb_a/model.safetensors.index.json
$TM train "${COMMON_NLLB[@]}" --steps 10 --output-dir $O/nllb_b --checkpoint-every 0
$TM train "${COMMON_NLLB[@]}" --steps 20 --output-dir $O/nllb_b --checkpoint-every 0 --resume
check "nllb resume = straight run (steps 11-20)" same_losses $O/nllb_a/train_log.jsonl $O/nllb_b/train_log.jsonl 11 20 1e-3
$TM train "${COMMON_NLLB[@]}" --steps 20 --output-dir $O/nllb_b --checkpoint-every 0 2>/dev/null
check "train refuses an existing run without --resume (exit 2)" test $? -eq 2
$TM train "${COMMON_NLLB[@]}" --steps 30 --lr 1e-3 --output-dir $O/nllb_b --resume 2>/dev/null
check "resume refuses changed settings (exit 2)" test $? -eq 2

section "NLLB averaging of two full models"
$TM average $O/nllb_a $O/nllb_b --out $O/nllb_avg 2>/dev/null
check "average refuses different runs (exit 2)" test $? -eq 2
$TM average $O/nllb_a $O/nllb_b --out $O/nllb_avg --allow-different-runs
check "average full models" test -f $O/nllb_avg/tune_mt.json
rm -rf $O/nllb_b

section "pre-emption: SIGTERM -> last/ + exit 75 -> resume"
$TM train "${COMMON_NLLB[@]}" --steps 100000 --output-dir $O/nllb_c --checkpoint-every 0 &
pid=$!
for i in $(seq 1 600); do [ -f $O/nllb_c/train_log.jsonl ] && [ "$(wc -l < $O/nllb_c/train_log.jsonl)" -ge 5 ] && break; sleep 1; done
kill -TERM $pid; wait $pid; rc=$?
check "SIGTERM exit code 75" test $rc -eq 75
check "SIGTERM wrote last/" test -f $O/nllb_c/last/trainer_state.json
st=$($PY -c "import json;print(json.load(open('$O/nllb_c/last/trainer_state.json'))['step'])")
$TM train "${COMMON_NLLB[@]}" --steps $((st + 3)) --output-dir $O/nllb_c --checkpoint-every 0 --resume
check "resume after SIGTERM finishes at step $((st + 3))" \
  $PY -c "import json,sys;sys.exit(json.load(open('$O/nllb_c/trainer_state.json'))['step']!=$((st + 3)))"
rm -rf $O/nllb_c

section "NLLB inference (full model), normalisation on/off, exit codes"
$TM infer --model $O/nllb_a --input $D/dev.ar --output $O/nllb_a.dev.en --ref $D/dev.en --ref $D/dev.en2
check "nllb infer: 20 lines" nlines $O/nllb_a.dev.en 20
$TM infer --model $O/nllb_a --input $D/dev.ar --output $O/nllb_a.dev.nonorm.en --normalize none > $O/nonorm.log 2>&1
check "--normalize none warns about the training pipeline" grep -q "differs from training" $O/nonorm.log
$TM infer --model $O/nllb_a --input $D/dev.ar --output $O/nllb_a.dev.en 2>/dev/null
check "existing output -> exit 3" test $? -eq 3
$TM infer --model $O/nllb_a --input $D/dev.ar --output $O/nllb_a.dev.en --if-exists skip
check "--if-exists skip -> exit 0" test $? -eq 0
$TM infer --model $O/nllb_a --input $D/dev.ar --output $O/x.en --context-size 3 2>/dev/null
check "NLLB with --context-size -> exit 2" test $? -eq 2
$TM infer --model $O/nllb_a --input $D/dev.ar --show-normalization 3
rm -rf $O/nllb_a $O/nllb_avg

section "NLLB LoRA + averaging + library"
$TM train "${COMMON_NLLB[@]}" --finetune lora --steps 20 --save-steps 10,20 --average-saves 10,20 \
  --output-dir $O/nllb_lora
check "nllb lora averaged adapter" test -f $O/nllb_lora/avg-10-20/adapter_model.safetensors
$TM infer --model $O/nllb_lora/avg-10-20 --input $D/dev.ar --output $O/nllb_lora.dev.en --ref $D/dev.en
check "nllb lora infer" nlines $O/nllb_lora.dev.en 20
$PY examples/library_translate.py --model $O/nllb_lora/checkpoint-20 --src-lang acm_Arab --tgt-lang eng_Latn \
  --input $D/dev.ar --ref $D/dev.en
check "library: Translator + sample + mbr.select + score" test $? -eq 0
$PY examples/library_train.py --model "$NLLB" --finetune lora --src-lang acm_Arab --tgt-lang eng_Latn \
  --train $D/train.tsv --output-dir $O/nllb_lib --steps 12
check "library: train with callback, then extend with resume" test -f $O/nllb_lib/adapter_model.safetensors
rm -rf $O/nllb_lora $O/nllb_lib

section "LLM QLoRA with context: 6 straight steps vs 3 + resume to 6"
COMMON_LLM=(--model "$LLM" --train $D/train.tsv --group-col 2 --train-flag-col 3 --src-lang "Arabic" --tgt-lang English
            --context-size 3 --context-dynamic --batch-size 2 --grad-accum 2 --max-length 512 --log-every 1 --no-progress)
$TM train "${COMMON_LLM[@]}" --steps 6 --save-steps 3,6 --average-saves 3,6 --checkpoint-every 2 \
  --output-dir $O/llm_a
check "llm train + averaged adapter" test -f $O/llm_a/avg-3-6/adapter_model.safetensors
$TM train "${COMMON_LLM[@]}" --steps 3 --output-dir $O/llm_b --checkpoint-every 0
$TM train "${COMMON_LLM[@]}" --steps 6 --output-dir $O/llm_b --checkpoint-every 0 --resume
check "llm resume ~ straight run (steps 4-6, rel. tol 5e-2)" \
  same_losses $O/llm_a/train_log.jsonl $O/llm_b/train_log.jsonl 4 6 5e-2

section "LLM inference: context + groups + need-file, sampling + MBR, profile rules"
$TM infer --model $O/llm_a/checkpoint-6 --input $D/dev.ar --output $O/llm.dev.en --context-size 3 \
  --group-file $D/dev.groups --need-file $D/dev.need --ref $D/dev.en --ref $D/dev.en2
check "llm infer: 20 lines" nlines $O/llm.dev.en 20
check "llm infer: need=0 lines are empty" \
  $PY -c "import sys;o=open('$O/llm.dev.en').read().split('\n')[:-1];n=open('$D/dev.need').read().split();sys.exit(any((x=='0')!=(y=='') for x,y in zip(n,o)))"
head -5 $O/llm.dev.en
$TM infer --model $O/llm_a/avg-3-6 --input $D/dev.ar --output $O/llm.samples.en --decoding sample --num-samples 3 \
  --context-size 3 --group-file $D/dev.groups
check "sampling wrote 3 sample files" test -f $O/llm.samples.en.s2
$TM mbr --out $O/llm.mbr.en --hyp-glob "$O/llm.samples.en.s*" --ref $D/dev.en --report $O/mbr.json
check "mbr over samples" nlines $O/llm.mbr.en 20
$TM score --hyp mbr=$O/llm.mbr.en --hyp s0=$O/llm.samples.en.s0 --ref $D/dev.en --ref $D/dev.en2 --paired-bs 100
case "$LLM" in *gemma-3*bnb-4bit*)
  $TM infer --model $O/llm_a/checkpoint-6 --input $D/dev.ar --output $O/beam.en --decoding beam 2>/dev/null
  check "beam search on 4-bit Gemma 3 refused (exit 4)" test $? -eq 4;;
esac
rm -rf $O/llm_a $O/llm_b

echo; echo "SMOKE TEST: $pass passed, $fail failed"
[ $fail -eq 0 ]
