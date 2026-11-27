# Recipes, configs and practical advice

## YAML configs

Every `train` option can be written in a YAML file, using the option names with underscores. Combine several
files with repeated `--config`; later files win, and command-line flags win over all files.

```bash
tune-mt train --config recipe:llm-stage1 --config recipe:24gb-gpu --config my_data.yaml --steps 3000
tune-mt train --config my.yaml --print-config        # show the resolved configuration
```

`examples/recipes/stage2_with_files.yaml` is a complete config with per-file columns and up-sampling.

## Shipped recipes (`tune-mt train --list-recipes`)

| recipe | what it is |
|---|---|
| `llm-stage1` | fresh LoRA (r16) on a 4-bit LLM, context-aware (K=10, dynamic), lr 1e-4, 2500 steps × 64 examples, snapshots every 500 |
| `llm-stage2` | continue a stage-1 checkpoint (`--init-from`) at lr 5e-5 for 750 steps, snapshots 250/500/750, averages 250+500 |
| `nllb-full` | NLLB full fine-tuning: Adafactor, lr 1e-5, batch 16 |
| `nllb-lora` | NLLB LoRA: r16 / alpha 32, AdamW lr 2e-4, batch 16 |
| `24gb-gpu` | memory overlay for ~27B 4-bit LLMs on 24 GB (micro-batch 2 × 32) |

Recipes set no data and no languages; you supply `--train`, `--src-lang`, `--tgt-lang` and `--output-dir`.

## Two-stage training for a low-resource variety (LLMs)

This recipe worked well for adapting an LLM to a dialect with little in-domain data:

1. **Stage 1:** general parallel data plus the in-domain data up-sampled (×4), lr 1e-4, for a few thousand steps
   of 64 examples. Keep snapshots.
2. **Stage 2:** `--init-from` a *late* stage-1 snapshot. Train on the in-domain data (×2) plus a replay sample of
   the general data, at lr 5e-5. The best snapshots are often early (250–500 steps of 64 examples), so keep
   several and compare them.
3. **Average** the best stage-2 snapshots (`--average-saves`).

```bash
tune-mt train --config recipe:llm-stage1 --model unsloth/gemma-3-27b-it-unsloth-bnb-4bit \
  --train general.tsv --train in_domain.tsv*4 --group-col 2 \
  --src-lang "Iraqi Arabic" --tgt-lang English --output-dir runs/s1 --resume
tune-mt train --config recipe:llm-stage2 --model unsloth/gemma-3-27b-it-unsloth-bnb-4bit \
  --init-from runs/s1/checkpoint-2000 --train in_domain.tsv*2 --train replay.tsv --group-col 2 \
  --src-lang "Iraqi Arabic" --tgt-lang English --output-dir runs/s2 --resume
```

## Advice from practice

- **Target style matters more than size.** Translations that are fluent rewrites train much better models than
  literal transcript-style targets (with fillers and false starts) when the test references are fluent.
- **Context helps conversational data.** Train with `--context-size 10 --context-dynamic`, and decode with
  `--context-size` around 20–30. Very long contexts can hurt.
- **Decoding:** for LLMs, greedy is usually at least as good as beam search. Sampling with MBR over samples of
  one model rarely beats greedy.
- **Combine systems:** MBR over *different* systems (`tune-mt mbr`) is a reliable gain, especially across model
  families.
- **Preference loss** (`--cpo-weight`) tends to lengthen outputs; check the length ratio before adopting it.
- **One direction:** for a one-way system keep `--direction src2tgt` (the default).
- **Check before training:** run `--dry-run` and `--show-prompt` to see exactly what the model will be trained
  on.
