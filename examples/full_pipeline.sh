#!/bin/bash
# train -> average -> translate with two systems -> MBR -> score, all on the toy data.
source "$(dirname "$0")/common.sh"
bash examples/01_finetune_llm_lora.sh
bash examples/03_finetune_nllb_full.sh
bash examples/04_finetune_nllb_lora.sh
bash examples/12_average_checkpoints.sh
bash examples/08_infer_with_context.sh
bash examples/10_mbr_systems.sh
bash examples/09_score.sh
