# Shared settings for the example scripts. Override any of them from the environment, e.g.
#   LLM=unsloth/Qwen2.5-7B-Instruct-bnb-4bit SRC="Egyptian Arabic" bash examples/01_finetune_llm_lora.sh
# Always set the language pair of YOUR data: the defaults below (Arabic -> English) match the toy data.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
TM=${TM:-tune-mt}                                   # or: TM="python -m tune_mt" without installing
LLM=${LLM:-unsloth/gemma-3-12b-it-unsloth-bnb-4bit}  # any HF chat LLM works
NLLB=${NLLB:-facebook/nllb-200-distilled-600M}
SRC=${SRC:-Arabic}; TGT=${TGT:-English}             # names for LLMs (free text allowed)
SRC_CODE=${SRC_CODE:-arb_Arab}; TGT_CODE=${TGT_CODE:-eng_Latn}  # FLORES-200 codes for NLLB
D=examples/data
OUT=${OUT:-examples/out}; mkdir -p "$OUT"
set -x
