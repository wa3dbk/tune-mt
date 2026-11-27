#!/bin/bash
# Resumable training. (1) interrupt a run with SIGTERM: it writes last/ and exits with code 75;
# (2) rerun the same command with --resume; (3) extend a finished run by raising --steps.
source "$(dirname "$0")/common.sh"
ARGS=(--model "$NLLB" --finetune lora --train $D/train.tsv --src-lang $SRC_CODE --tgt-lang $TGT_CODE
      --batch-size 8 --checkpoint-every 20 --output-dir $OUT/resume_demo)
$TM train "${ARGS[@]}" --steps 100000 --overwrite &
pid=$!; sleep 90; kill -TERM $pid; wait $pid; echo "exit code: $? (75 = pre-empted, resubmit with --resume)"
$TM train "${ARGS[@]}" --steps 150 --resume          # continues from last/
$TM train "${ARGS[@]}" --steps 200 --resume          # extends the finished run to 200 steps

# On a cluster, put --resume in the job and resubmit on exit code 75, e.g. with SGE:
#   qsub -notify job.sh      (SGE sends SIGUSR1 before killing a job; tune-mt handles SIGTERM and SIGUSR1)
#   job.sh:  tune-mt train ... --resume; [ $? -eq 75 ] && qsub -notify job.sh
