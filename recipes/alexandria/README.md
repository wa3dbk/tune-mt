# Recipe: dialectal Arabic → English on Alexandria

A complete, runnable example on a public dataset that uses every part of tune-mt:

| step | script | tune-mt features |
|---|---|---|
| download and convert the data | `prepare_data.py` | TSV with a header and named columns, conversation ids, subset files |
| fine-tune 5 LLMs (QLoRA) and NLLB-200 (full and LoRA) | `train.sh NAME` | YAML configs, context-aware training, resumable runs, checkpoint averaging |
| translate with the untuned models | `zero_shot.sh NAME` | inference from a Hub model without fine-tuning |
| pick a checkpoint on a small dev set, translate the test set | `decode.sh NAME` | context-aware inference, settings read from `tune_mt.json`, scoring |
| sample N translations and choose by MBR | `sample_mbr.sh NAME [N]` | sampling, MBR over samples |
| choose the systems to combine, with the selection curve | `ensemble_select.sh` | `mbr-select`: greedy forward selection (Caruana et al., 2004) on devsmall, applied to test |
| combine all systems and report | `combine_score.sh` | MBR over systems (and samples), per-dialect subsets, paired bootstrap |

## The data

[Alexandria](https://github.com/UBC-NLP/Alexandria) is a multi-domain, multi-turn conversational MT dataset
between English and 13 Arabic dialects at city level, over 11 domains. See El Mekki et al. (ACL 2026) below.
The recipe translates **dialect → English**, one conversation turn at a time. The model sees up to 3 previous turns
of the same conversation as context.

| split | turns | conversations | dialects |
|---|---:|---:|---|
| train | 66,480 | 21,146 | 11: EG JO LB MA MR OM PS SA SY TN YE |
| dev | 12,250 | 3,963 | the same 11 |
| devsmall (first ≥ 100 turns of each dev dialect) | 1,116 | 347 | the same 11 |
| test (Alexandria *Public Test*) | 14,442 | 4,706 | 13: also Libya (LY) and Sudan (SD) |

Libya and Sudan have no training data, so the `unseen` scores measure how the models handle dialects they were not
fine-tuned on. Alexandria's *Private Test* split is not distributed.

All 13 dialects are mixed in one training set under a single source-language name, `Dialectal Arabic`. NLLB needs a
FLORES-200 code for that name, so its configs map it to `arb_Arab` (`src_code: arb_Arab`).

Alexandria is released under **CC BY-NC 4.0**, for non-commercial use. Please cite the paper if you use it.

## Requirements

```bash
pip install -e ".[unsloth]" datasets      # from the tune-mt checkout
```

- A GPU with 24 GB or more. The 24B and 27B models use a micro-batch of 2 instead of 4.
- Access to the Hugging Face Hub (see the main README).

The models are the Unsloth 4-bit checkpoints listed in [`models.tsv`](models.tsv). Edit that file to add or remove
models; any chat LLM on the Hub works.

## Run

Everything, on one GPU (each step skips work already done, so re-running continues an interrupted run):

```bash
bash recipes/alexandria/run_all.sh
MODELS="gemma3-12b nllb-1.3b-full" bash recipes/alexandria/run_all.sh     # a subset of models.tsv
```

Step by step (on a cluster, submit each line as its own job; the models are independent):

```bash
python recipes/alexandria/prepare_data.py --out data/alexandria
recipes/alexandria/train.sh gemma3-12b            # -> runs/alexandria/gemma3-12b/
recipes/alexandria/decode.sh gemma3-12b           # -> runs/alexandria/outputs/test.gemma3-12b.en
recipes/alexandria/zero_shot.sh gemma3-12b        # -> runs/alexandria/outputs/test.zeroshot.<model>.en
recipes/alexandria/sample_mbr.sh gemma3-12b 8     # -> runs/alexandria/outputs/test.gemma3-12b.mbr8.en
recipes/alexandria/sample_mbr.sh gemma3-12b 8 devsmall   # optional: samples on devsmall, for ensemble_select.sh
recipes/alexandria/ensemble_select.sh --max-size 40   # -> runs/alexandria/mbr_select.tsv (curve), outputs/test.mbr-select.en
recipes/alexandria/combine_score.sh               # -> runs/alexandria/results.md
```

`DATA`, `RUNS`, `TM` (the tune-mt command) and `PY` can be set in the environment; see `common.sh`. Extra
options after the model name are passed to tune-mt, e.g. `train.sh gemma3-12b --steps 500 --no-progress`.

What a training run does (shown with `train.sh NAME --dry-run`, or `--print-config` for the resolved settings):

```bash
tune-mt train --config recipes/alexandria/configs/data.yaml --config recipes/alexandria/configs/llm.yaml \
  --model unsloth/gemma-3-12b-it-unsloth-bnb-4bit --train data/alexandria/train.tsv \
  --output-dir runs/alexandria/gemma3-12b --resume
```

- [`configs/data.yaml`](configs/data.yaml): columns and language pair.
- [`configs/llm.yaml`](configs/llm.yaml): QLoRA r16 with context size 3. Steps are 1000 at an effective batch of
  64, which is about one epoch. It saves steps 250/500/750/1000 and averages 750 and 1000.
- [`configs/nllb-full.yaml`](configs/nllb-full.yaml) and [`configs/nllb-lora.yaml`](configs/nllb-lora.yaml): 20k
  steps at batch 16, about 5 epochs.

`decode.sh` translates `devsmall` with every saved checkpoint and with the averaged one. It keeps the best by
chrF++ (`outputs/NAME.selected`) and translates the test set with it. The language pair, prompt, context size and
normalisation all come from the checkpoint, so the commands only give the conversation ids (`--group-file`).

## Results

Alexandria Public Test: 14,442 turns, one reference, scored with sacreBLEU 2.6.0. The run used the configs as
shipped, on RTX 4090 GPUs (24 GB). `seen` covers the 11 dialects in the training data and `unseen` covers Libya and
Sudan. Δ is the chrF++ difference to the best MBR combination (systems + samples), from a paired bootstrap with 1,000 samples. Every other Δ
in this table has p < 0.001.

| system | BLEU | chrF++ | chrF++ seen | chrF++ unseen | Δ chrF++ |
|---|---:|---:|---:|---:|---:|
| **MBR over the 7 fine-tuned systems + 16 samples** (`combine_score.sh`) | 51.5 | **67.6** | 68.0 | **65.3** | — |
| **same 23 candidates, members chosen by forward selection** (`ensemble_select.sh`) | **51.8** | **67.6** | **68.1** | **65.3** | +0.0 (p = 0.25) |
| MBR over the 7 fine-tuned systems | 50.8 | 66.6 | 67.1 | 64.2 | −1.0 |
| Gemma-3-27B-it, QLoRA + MBR over 8 samples | 49.4 | 66.0 | 66.4 | 64.2 | −1.6 |
| Gemma-3-27B-it, QLoRA | 50.2 | 66.0 | 66.3 | 64.1 | −1.7 |
| Gemma-3-12B-it, QLoRA + MBR over 8 samples (`sample_mbr.sh`) | 47.3 | 64.4 | 64.8 | 62.2 | −3.2 |
| Gemma-3-12B-it, QLoRA | 48.0 | 64.3 | 64.7 | 62.1 | −3.4 |
| Qwen2.5-14B-Instruct, QLoRA | 44.4 | 61.7 | 62.0 | 59.8 | −6.0 |
| Mistral-Small-24B-Instruct-2501, QLoRA | 44.8 | 61.4 | 61.8 | 59.2 | −6.2 |
| Qwen3-14B, QLoRA | 44.3 | 61.4 | 61.7 | 59.6 | −6.3 |
| NLLB-200-distilled-1.3B, full fine-tuning | 42.6 | 60.2 | 60.7 | 57.4 | −7.4 |
| NLLB-200-distilled-1.3B, LoRA | 42.6 | 60.1 | 60.7 | 57.0 | −7.5 |
| *not fine-tuned* (`zero_shot.sh`): Gemma-3-27B-it | 34.0 | 56.0 | 56.3 | 54.5 | −11.6 |
| Gemma-3-12B-it | 34.9 | 55.8 | 56.0 | 54.4 | −11.9 |
| Qwen2.5-14B-Instruct | 30.8 | 52.1 | 52.3 | 51.2 | −15.5 |
| Qwen3-14B | 28.9 | 50.9 | 51.0 | 50.1 | −16.7 |
| Mistral-Small-24B-Instruct-2501 | 24.4 | 43.5 | 43.5 | 43.4 | −24.1 |
| NLLB-200-distilled-1.3B (`arb_Arab`) | 20.9 | 41.0 | 41.0 | 40.8 | −26.6 |

chrF++ per dialect:

| system | EG | JO | LB | LY* | MA | MR | OM | PS | SA | SD* | SY | TN | YE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MBR over systems + samples, forward selection | 67.1 | 69.0 | 68.8 | 60.3 | 62.9 | 59.8 | 67.9 | 69.2 | 70.9 | 70.2 | 73.9 | 73.8 | 65.4 |
| MBR over systems + samples | **67.1** | **68.9** | **68.8** | **60.4** | **63.1** | **59.6** | **67.8** | **69.2** | **71.0** | **70.2** | **73.8** | **74.0** | **65.1** |
| MBR over systems | 66.0 | 68.0 | 67.9 | 59.2 | 61.2 | 58.6 | 66.7 | 68.4 | 70.5 | 69.2 | 73.3 | 72.7 | 64.4 |
| Gemma-3-27B | 65.7 | 67.0 | 67.0 | 59.4 | 61.1 | 57.2 | 65.9 | 67.8 | 70.1 | 68.6 | 72.1 | 72.0 | 63.2 |
| Gemma-3-12B | 64.4 | 65.8 | 65.9 | 57.4 | 59.4 | 54.5 | 64.5 | 66.2 | 68.2 | 66.8 | 70.8 | 70.3 | 61.1 |
| Qwen2.5-14B | 61.4 | 63.6 | 63.0 | 55.9 | 54.3 | 53.4 | 61.3 | 64.0 | 66.3 | 63.7 | 68.2 | 66.5 | 59.6 |
| NLLB-1.3B full | 59.2 | 62.4 | 61.7 | 53.0 | 54.3 | 52.9 | 60.4 | 62.0 | 63.9 | 61.8 | 67.6 | 66.5 | 56.6 |
| Gemma-3-27B, not fine-tuned | 57.2 | 57.0 | 59.1 | 50.0 | 52.1 | 43.2 | 55.2 | 58.2 | 59.4 | 59.1 | 63.6 | 61.1 | 52.9 |

\* not in the training data. The full table, with every system, is written to `runs/alexandria/results.md`.

What the numbers show:

- **Fine-tuning gives the largest gain.** QLoRA adds +8.5 to +18 chrF++ to the LLMs, and fine-tuning adds +19 to
  NLLB-1.3B. Fine-tuned models also rank differently: Mistral-24B is the weakest LLM without fine-tuning, but it
  is level with the Qwen models after it. NLLB-1.3B, full or LoRA, ends within about 1.5 chrF++ of the 14B LLMs.
- **Gemma 3 is the strongest family**, and the 27B model is ahead of the 12B by 1.7 chrF++. Without fine-tuning,
  the two sizes are tied.
- **Unseen dialects benefit too.** Libya and Sudan gain nearly as much from fine-tuning as the dialects in the
  training data (Gemma-3-27B: +9.6 chrF++ unseen, +10.0 seen). Sudanese is translated about as well as the
  seen Gulf and Levantine dialects. Libyan is close to the Maghrebi dialects (MA, MR), which are the hardest for
  every system.
- **MBR over systems beats the best single system** by +0.7 chrF++ and +0.6 BLEU, with p < 0.001. Every system
  provides some of the selected translations, NLLB included. The utility matters: chrF++ (the default,
  `MBR_UTILITY`) gives 66.6, while sentence-level BLEU gives 66.2.
- **MBR over 8 samples of one model does not help here.** Each sample scores far below greedy decoding (57.7 vs
  64.3 chrF++ for Gemma-3-12B), and MBR over samples plus greedy ends level with greedy (+0.1 chrF++, −0.7 BLEU).
  The same holds for Gemma-3-27B (66.0 vs 66.0). MBR over samples needs many more samples than 8 (tens to
  hundreds). The settings to change are `--num-samples`, and `--epsilon` / `--temperature` for sharper samples.
- **But samples help as extra candidates in the system combination.** Adding the 16 Gemma samples to the 7
  systems gives +1.0 chrF++ over the systems alone, and +1.7 chrF++ / +1.3 BLEU over Gemma-3-27B.
  `combine_score.sh` does this automatically when samples exist.
- **Forward selection (`ensemble_select.sh`) needs only 5 of the 7 systems.** On devsmall it adds Gemma-3-27B,
  Gemma-3-12B, NLLB-LoRA, Qwen2.5-14B and Mistral-24B, then only re-weights them. Qwen3-14B and NLLB-full are
  never chosen. On test, the selected ensemble gives 66.7 chrF++ / 51.0 BLEU, against 66.6 / 50.8 for all 7
  systems with equal weights.
- **With the 16 samples in the pool (23 candidates), forward selection gives the best result: 67.6 chrF++ /
  51.8 BLEU.** This is level with uniform MBR over all 23 on chrF++ (67.6; the difference is not significant,
  p = 0.25) and +0.3 BLEU above it (51.5). The
  first 4 steps are the same as over 7 systems; then Gemma samples are added, and NLLB-full and Qwen3-14B, never
  chosen against 7 systems, join at steps 10 and 13. The curve still rises at 20 members, so the recipe was run
  with `ensemble_select.sh --max-size 40`; it flattens at about 25 members. 9 members already give 67.1 and 13
  give 67.5. The whole curve is in `runs/alexandria/mbr_select.tsv`.

Cost on one RTX 4090:

| | training (1 epoch) | test translation (14k turns) |
|---|---:|---:|
| Gemma-3-12B | 2 h 56 | 1 h 09 |
| Gemma-3-27B | 6 h 05 | 4 h 24 |
| Qwen2.5-14B / Qwen3-14B | 3 h 12 / 3 h 25 | 1 h 32 |
| Mistral-24B | 5 h 20 | 2 h 12 |
| NLLB-1.3B full / LoRA (5 epochs) | 2 h 16 / 1 h 16 | 13 / 17 min (beam 4) |

Sampling 8 translations per line takes about 6 h for Gemma-3-12B. Choosing the checkpoint on `devsmall` takes 5 to
20 min per candidate.

## Released checkpoints

The 7 fine-tuned systems are on the Hugging Face Hub. Each repo holds the checkpoint selected above (the
average of the last two saves), its `tune_mt.json` and a model card with the scores.

| repo | model |
|---|---|
| [`wa3dbk/tune-mt-alexandria-gemma3-27b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-gemma3-27b) | Gemma-3-27B-it, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-gemma3-12b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-gemma3-12b) | Gemma-3-12B-it, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-qwen2.5-14b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-qwen2.5-14b) | Qwen2.5-14B-Instruct, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-mistral-24b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-mistral-24b) | Mistral-Small-24B-Instruct-2501, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-qwen3-14b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-qwen3-14b) | Qwen3-14B, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-nllb-1.3b-full`](https://huggingface.co/wa3dbk/tune-mt-alexandria-nllb-1.3b-full) | NLLB-200-distilled-1.3B, full fine-tuning |
| [`wa3dbk/tune-mt-alexandria-nllb-1.3b-lora`](https://huggingface.co/wa3dbk/tune-mt-alexandria-nllb-1.3b-lora) | NLLB-200-distilled-1.3B, LoRA adapter |

```bash
# conversation context: give the conversation ids, as in decode.sh
tune-mt infer --model wa3dbk/tune-mt-alexandria-gemma3-27b --input $DATA/test.ar --group-file $DATA/test.groups \
  --output test.gemma3-27b.en --ref $DATA/test.en
```

tune-mt downloads the repo and uses its training settings. They are released for **non-commercial research use**:
the training data is CC BY-NC 4.0, and each model also inherits the terms of its base model (Gemma Terms of Use
for Gemma 3; Apache 2.0 for Qwen2.5, Qwen3 and Mistral-Small-24B-2501; CC BY-NC 4.0 for NLLB-200).

## Citation

```bibtex
@inproceedings{el-mekki-etal-2026-alexandria,
    title = "Alexandria: A Multi-Domain Dialectal {A}rabic Machine Translation Dataset for Culturally Inclusive and Linguistically Diverse {LLM}s",
    author = "El Mekki, Abdellah and others",
    booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.1503/",
    doi = "10.18653/v1/2026.acl-long.1503",
    pages = "32567--32592"
}
```
