# tune-mt

Fine-tune and run translation models from one command line tool or Python library:

- **decoder-only LLMs** (Gemma 3, Qwen2.5 / Qwen3, Mistral, or any Hugging Face chat model) with LoRA / QLoRA,
  optionally with **conversation context** (previous sentences of the same dialogue in the prompt);
- **NLLB-200** with **full fine-tuning** or **LoRA**.

```
tune-mt train        fine-tune (resumable from checkpoints)
tune-mt infer        translate a file: greedy / beam / sampling, context-aware, optional scoring
tune-mt average      average checkpoints (LoRA adapters or full models)
tune-mt score        BLEU / chrF / chrF++ / TER, several references, subsets, paired bootstrap
tune-mt mbr          MBR selection over several systems' outputs or over N samples
tune-mt mbr-select   choose the systems to combine: greedy forward selection on a dev set, with the curve
```

The tool is generic: any language pair works. The defaults are **Arabic → English**. Always pass
`--src-lang` / `--tgt-lang` for your own data.

## Install

```bash
git clone https://github.com/wa3dbk/tune-mt.git tune-mt && cd tune-mt
pip install -e .              # transformers + PEFT (+ bitsandbytes for 4-bit)
pip install -e ".[unsloth]"   # recommended for LLMs on NVIDIA GPUs: faster QLoRA, required to decode 4-bit Gemma 3
```

Python ≥ 3.10. The dependency versions are pinned in `pyproject.toml` to the set the tool was developed and tested
with: torch 2.10.0, transformers 4.57.6, peft 0.18.1, unsloth 2026.1.4, bitsandbytes 0.49.1.

Without installing, run it from the repository with `PYTHONPATH=src python -m tune_mt ...`.

Install the `torch` build that matches your CUDA version first (see pytorch.org), then install tune-mt.

**Hugging Face Hub access.** Hub model ids such as `unsloth/gemma-3-12b-it-unsloth-bnb-4bit` or
`facebook/nllb-200-distilled-600M` are downloaded on first use. With Unsloth, the machine also needs Hub access
afterwards, because Unsloth looks Hub ids up online even when the model is already cached. On machines without
internet access (e.g. cluster GPU nodes):
- download the model once on a machine that has access (`huggingface-cli download MODEL --local-dir DIR`);
- pass that local directory to `--model`.

Adapter checkpoints written by tune-mt are local directories, so they load offline as long as their base model
can be found. Gated models (e.g. Gemma) need `huggingface-cli login` and acceptance of the model licence on the Hub.

Unsloth writes an `unsloth_compiled_cache/` directory in the current working directory. It is a cache and can be
deleted.

## Quick start

The repository ships a small Arabic–English toy dataset in `examples/data/`:
- `train.tsv`: 100 pairs in 10 conversations; columns are source, target, conversation id, train flag.
- `dev.ar`: 20 lines to translate, with references `dev.en` and `dev.en2`.

```bash
# 1. fine-tune an LLM with QLoRA, giving it the 3 previous sentences of each conversation as context
tune-mt train --model unsloth/gemma-3-12b-it-unsloth-bnb-4bit \
  --train examples/data/train.tsv --group-col 2 \
  --src-lang Arabic --tgt-lang English \
  --context-size 3 --context-dynamic \
  --steps 100 --grad-accum 8 --save-steps 50,100 --output-dir runs/gemma --resume

# 2. translate with the same context, and score against two references
tune-mt infer --model runs/gemma/checkpoint-100 --input examples/data/dev.ar --output dev.gemma.en \
  --src-lang Arabic --tgt-lang English --context-size 3 --group-file examples/data/dev.groups \
  --ref examples/data/dev.en --ref examples/data/dev.en2

# 3. NLLB: full fine-tuning (default) or --finetune lora; languages as FLORES-200 codes
tune-mt train --model facebook/nllb-200-distilled-600M --train examples/data/train.tsv \
  --src-lang arb_Arab --tgt-lang eng_Latn --steps 200 --batch-size 8 --output-dir runs/nllb
tune-mt infer --model runs/nllb --input examples/data/dev.ar --output dev.nllb.en --ref examples/data/dev.en

# 4. combine systems with MBR, then compare everything
tune-mt mbr --out dev.mbr.en --hyp dev.gemma.en --hyp dev.nllb.en --hyp examples/data/dev.en2
tune-mt score --hyp gemma=dev.gemma.en --hyp nllb=dev.nllb.en --hyp mbr=dev.mbr.en \
  --ref examples/data/dev.en --paired-bs
```

The same steps from Python:

```python
import tune_mt as tm

cfg = tm.TrainConfig(model="facebook/nllb-200-distilled-600M", finetune="lora",
                     train=["examples/data/train.tsv"], src_lang="arb_Arab", tgt_lang="eng_Latn",
                     steps=200, batch_size=8, save_steps=[100, 200], output_dir="runs/nllb-lora")
tm.train(cfg, resume=True)

with tm.Translator.load("runs/nllb-lora/checkpoint-200") as tr:
    hyps = tr.translate(open("examples/data/dev.ar").read().splitlines())
print(tm.score({"nllb-lora": hyps}, [open("examples/data/dev.en").read().splitlines()]))
```

## Key ideas

- **The model decides.** `--model` is inspected without loading weights. It selects the architecture (causal
  LLM or NLLB) and a *profile* that handles family quirks:
  - Gemma 3 gets bf16 autocast and must decode 4-bit checkpoints with Unsloth;
  - Qwen3 has its thinking mode switched off;
  - base models without a chat template get ChatML.

  See [docs/models.md](docs/models.md).
- **Training and inference stay consistent.** Every checkpoint holds a `tune_mt.json` with:
  - the language pair;
  - the prompt template;
  - the context settings;
  - the normalisation pipeline.

  `infer` uses these by default and warns when you override them.
- **Resumable.** Checkpoints hold the optimiser, scheduler and random-number state:
  - `--resume` continues exactly where a run stopped;
  - SIGTERM / SIGUSR1 save `last/` and exit with code 75;
  - inference resumes from `OUTPUT.partial`.
- **Normalisation on by default, and visible.** The default pipeline is Moses punctuation normalisation,
  removal of non-printable characters, then NFKC. You can extend it, replace it with your own Python function,
  or turn it off with `--normalize none`. See [docs/normalization.md](docs/normalization.md).
- **Aligned outputs.** There is one output line per input line. Blank input lines give blank output lines.

## Example results

[`recipes/alexandria/`](recipes/alexandria/) reproduces a complete experiment on
[Alexandria](https://github.com/UBC-NLP/Alexandria), dialectal Arabic → English, 13 dialects. The table shows
chrF++ / BLEU on the Public Test split. Each system was fine-tuned for one run with the shipped configs, on one
24 GB GPU.

| system | not fine-tuned | fine-tuned |
|---|---:|---:|
| Gemma-3-27B-it (QLoRA) | 56.0 / 34.0 | **66.0 / 50.2** |
| Gemma-3-12B-it (QLoRA) | 55.8 / 34.9 | 64.3 / 48.0 |
| Qwen2.5-14B-Instruct (QLoRA) | 52.1 / 30.8 | 61.7 / 44.4 |
| Mistral-Small-24B-2501 (QLoRA) | 43.5 / 24.4 | 61.4 / 44.8 |
| Qwen3-14B (QLoRA) | 50.9 / 28.9 | 61.4 / 44.3 |
| NLLB-200-distilled-1.3B (full) | 41.0 / 20.9 | 60.2 / 42.6 |
| `tune-mt mbr` over the 7 fine-tuned systems | | 66.6 / 50.8 |
| `tune-mt mbr` over the 7 systems + 16 samples of the two Gemma models | | **67.6** / 51.5 |
| same 23 candidates, members chosen by `tune-mt mbr-select` on dev | | **67.6 / 51.8** |

Per-dialect scores and the findings are in the [recipe README](recipes/alexandria/README.md#results).

## Released checkpoints

The 7 fine-tuned Alexandria systems are on the Hugging Face Hub, at [huggingface.co/wa3dbk](https://huggingface.co/wa3dbk). A repo
written by tune-mt holds a `tune_mt.json`, so `--model` accepts its Hub id directly: tune-mt downloads it and
applies the training settings (language pair, prompt, context, normalisation).

```bash
tune-mt infer --model wa3dbk/tune-mt-alexandria-gemma3-27b --input test.ar --output test.en \
  --group-file test.groups        # conversation ids, so the model sees the previous turns
```

| repo | model |
|---|---|
| [`wa3dbk/tune-mt-alexandria-gemma3-27b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-gemma3-27b) | Gemma-3-27B-it, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-gemma3-12b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-gemma3-12b) | Gemma-3-12B-it, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-qwen2.5-14b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-qwen2.5-14b) | Qwen2.5-14B-Instruct, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-mistral-24b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-mistral-24b) | Mistral-Small-24B-Instruct-2501, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-qwen3-14b`](https://huggingface.co/wa3dbk/tune-mt-alexandria-qwen3-14b) | Qwen3-14B, QLoRA adapter |
| [`wa3dbk/tune-mt-alexandria-nllb-1.3b-full`](https://huggingface.co/wa3dbk/tune-mt-alexandria-nllb-1.3b-full) | NLLB-200-distilled-1.3B, full fine-tuning |
| [`wa3dbk/tune-mt-alexandria-nllb-1.3b-lora`](https://huggingface.co/wa3dbk/tune-mt-alexandria-nllb-1.3b-lora) | NLLB-200-distilled-1.3B, LoRA adapter |

Released for non-commercial research use only: Alexandria is CC BY-NC 4.0, and each model also inherits the
terms of its base model (the Gemma Terms of Use for Gemma 3).

## Documentation

| | |
|---|---|
| [docs/train.md](docs/train.md) | `tune-mt train`: data format, every option, checkpoints and resuming |
| [docs/infer.md](docs/infer.md) | `tune-mt infer`: inputs, context, decoding, exit codes |
| [docs/helpers.md](docs/helpers.md) | `average`, `score`, `mbr`, `mbr-select` |
| [docs/normalization.md](docs/normalization.md) | the normalisation pipeline: inspect, change, extend, disable |
| [docs/models.md](docs/models.md) | supported models, profiles, adding a model family, GPU memory |
| [docs/library.md](docs/library.md) | the Python API |
| [docs/recipes.md](docs/recipes.md) | shipped recipes, YAML configs, practical advice |
| [examples/](examples/) | runnable scripts: fine-tuning, inference, resuming, normalisation, scoring, MBR, averaging |
| [recipes/alexandria/](recipes/alexandria/) | a full experiment on a public dataset (dialectal Arabic → English): 5 LLMs and NLLB, MBR, per-dialect scores |

## Tests

```bash
pip install -e ".[test]" && pytest                # CPU tests (no GPU, no downloads)
PY=python tests/gpu_smoke.sh runs/smoke           # end-to-end GPU test on the toy data (LLM + NLLB)
```

## Citation

```bibtex
@misc{benkheder2026tunemt,
  title        = {tune-mt: Fine-Tuning, Decoding and Combining {LLM} and {NLLB} Translation Models from One
                  Command Line},
  author       = {Ben Kheder, Waad},
  year         = {2026},
  howpublished = {\url{https://github.com/wa3dbk/tune-mt}}
}
```

The paper describing the tool, with the Alexandria experiment as a tutorial: [paper/tune-mt.pdf](paper/tune-mt.pdf).

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Waad Ben Kheder. The released checkpoints have their own licences
(see above).
