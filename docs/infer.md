# `tune-mt infer`

```
tune-mt infer --model MODEL_OR_CHECKPOINT --input FILE --output FILE --src-lang L --tgt-lang L [options]
```

`--model` can be:
- a base model (HF id or directory);
- a LoRA adapter directory (LLM or NLLB; the base model is read from `adapter_config.json`);
- a merged model;
- an NLLB checkpoint;
- an averaged checkpoint;
- a tune-mt checkpoint published on the Hugging Face Hub, by its id (e.g.
  `wa3dbk/tune-mt-alexandria-gemma3-27b`). A Hub repo that holds a `tune_mt.json` is downloaded once to the
  Hub cache and then used like a local checkpoint, training settings included.

For a checkpoint written by `tune-mt train`, these default to the values in its `tune_mt.json`:
- language pair;
- prompt template;
- context separator;
- normalisation pipeline;
- quantisation.

Passing a different value works, but prints a warning. For other models the defaults are `Arabic` → `English`,
the `default` prompt and the `default` normalisation.

The output has exactly one line per input line. Blank input lines produce blank output lines, and every generation
is flattened to a single line. With `--need-file`, lines marked 0 also produce empty output.

## Options

### Input / output

| option | default | description |
|---|---|---|
| `--input` | required | text file (one segment per line), a TSV with `--input-format tsv`, or `-` for stdin |
| `--output` | required | file or `-` for stdout |
| `--input-format` | `text` | `tsv`: read `--src-col` (and optionally `--group-col`, `--need-col`) from the file; `--header` for names |
| `--group-file` | – | one conversation id per line; context never crosses conversations |
| `--need-file` | – | one `1`/`0` per line; 0-lines are not translated (empty output) but still serve as context |
| `--if-exists` | `error` | `error` (exit 3), `skip` (exit 0, for batch scripts) or `overwrite` |

### Languages, prompt, text

| option | default | description |
|---|---|---|
| `--src-lang`, `--tgt-lang` | checkpoint, else Arabic / English | names or FLORES-200 codes (see `--list-languages`) |
| `--src-code`, `--tgt-code` | | NLLB: codes for custom names |
| `--prompt` | checkpoint, else `default` | **LLM** prompt template |
| `--normalize` | checkpoint, else `default` | `none` disables normalisation. See [normalization.md](normalization.md). |
| `--context-size K` | `0` | **LLM**: up to K previous non-blank lines of the same conversation as context. Models trained with `--context-dynamic` accept any K; larger K needs more memory. |
| `--context-separator` | checkpoint | |

### Decoding

| option | default | description |
|---|---|---|
| `--decoding` | `auto` | `greedy` (LLM default), `beam` (NLLB default) or `sample` |
| `--num-beams` | `4` | with `beam` |
| `--num-samples N` | `1` | with `sample`: N outputs per line in `OUTPUT.s0 … OUTPUT.s{N-1}`; `OUTPUT` holds sample 0 |
| `--epsilon`, `--temperature` | `0.02`, `1.0` | epsilon sampling |
| `--max-new-tokens` | `256` (LLM), `32+3x` (NLLB) | an integer, or `A+Bx` = A + B × input length in tokens |
| `--max-input-length` | `auto` | LLM: 1024 for K ≤ 10, 2048 for K ≤ 20, 3072 above; NLLB: 1024 |
| `--batch-size` | `auto` | LLM: 16 / 12 / 8 depending on K, divided by about 3 for models over 20B parameters; NLLB: 10. A batch that runs out of GPU memory is split in halves and retried. |
| `--backend` | `auto` | **LLM**: `unsloth` (greedy and sampling, when installed) or `hf` (transformers + PEFT; needed for beam search) |
| `--quant` | checkpoint, else `4bit` (LLM) / `none` (NLLB) | |
| `--seed` | `1` | for sampling |

### Scoring

`--ref FILE` (repeatable, for several references) prints sacreBLEU scores at the end. It also writes
`OUTPUT.scores.json`. Choose the metrics with `--metrics bleu,chrf,chrf++,ter`.

### Inspection

| option | description |
|---|---|
| `--list-languages [QUERY]` | language names and FLORES-200 codes |
| `--show-normalization [N]` | print the first N input lines that the normalisation pipeline changes, then exit |
| `--show-profile` | the resolved model profile and the checkpoint's `tune_mt.json` |

## Files written

| file | contents |
|---|---|
| `OUTPUT` | translations, one per input line |
| `OUTPUT.s<k>` | samples (with `--num-samples`) |
| `OUTPUT.log` | JSON: resolved settings (model, backend, languages, normalisation, decoding, batch size…), timing, warnings |
| `OUTPUT.scores.json` | with `--ref` |
| `OUTPUT.partial` | while running. Finished lines are appended as they are produced, and a rerun of the same command resumes from it. Deleted at the end. |

## Model-specific rules

- **Beam search on LLMs** runs only with the `hf` backend. 4-bit Gemma 3 checkpoints cannot be decoded with that
  backend, so beam search on them is refused with exit code 4. Use greedy decoding or sampling.
- **NLLB** has no prompt and no context. `--context-size` and `--prompt` are rejected (exit 2).

## Examples

```bash
# context-aware LLM decoding, scoring against two references
tune-mt infer --model runs/gemma/checkpoint-500 --input dev.ar --output dev.en \
  --src-lang "Iraqi Arabic" --tgt-lang English --context-size 20 --group-file dev.groups \
  --ref dev.ref1 --ref dev.ref2

# only translate the lines flagged 1, keeping the others as context
tune-mt infer --model runs/gemma --input doc.ar --output doc.en --src-lang Arabic --tgt-lang English \
  --context-size 10 --need-file doc.need

# NLLB, without normalisation, reading the source from a TSV
tune-mt infer --model facebook/nllb-200-distilled-1.3B --input test.tsv --input-format tsv --src-col 0 \
  --src-lang arb_Arab --tgt-lang eng_Latn --output test.en --normalize none

# 8 samples per line for MBR
tune-mt infer --model runs/gemma --input dev.ar --output dev.samples --src-lang Arabic --tgt-lang English \
  --decoding sample --num-samples 8
tune-mt mbr --out dev.mbr --hyp-glob 'dev.samples.s*'
```

## Exit codes

| code | meaning |
|---|---|
| 0 | success, or skipped with `--if-exists skip` |
| 1 | runtime error |
| 2 | bad options |
| 3 | output exists |
| 4 | the model cannot do what was asked |
