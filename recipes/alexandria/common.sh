# Shared settings of the Alexandria recipe. Every variable can be overridden from the environment.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TM=${TM:-tune-mt}                 # e.g. TM="python -m tune_mt" to run from a checkout
PY=${PY:-python}
DATA=${DATA:-data/alexandria}     # written by prepare_data.py
RUNS=${RUNS:-runs/alexandria}     # checkpoints: $RUNS/<name>/ ; translations: $RUNS/outputs/
OUT=$RUNS/outputs
SRC_LANG="Dialectal Arabic"
TGT_LANG="English"
MBR_UTILITY=${MBR_UTILITY:-chrf++}   # MBR utility; chrF++ selects better than sentence BLEU on this data
mkdir -p "$OUT/samples"

die() { echo "error: $*" >&2; exit 2; }
# models.tsv: name <TAB> model <TAB> extra train options (config paths relative to this directory)
model_of() { awk -F'\t' -v n="$1" '$1==n {print $2}' "$HERE/models.tsv"; }
opts_of()  { awk -F'\t' -v n="$1" '$1==n {print $3}' "$HERE/models.tsv" | sed "s#configs/#$HERE/configs/#g"; }
all_names() { awk -F'\t' '!/^#/ && NF {print $1}' "$HERE/models.tsv"; }
is_nllb()  { case "$(model_of "$1")" in *nllb*) return 0;; *) return 1;; esac; }
