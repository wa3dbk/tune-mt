# `tune-mt train`

```
tune-mt train --model MODEL --train FILE[*N] [--train ...] --src-lang L --tgt-lang L --output-dir DIR [options]
tune-mt train --config recipe.yaml [--config overlay.yaml] [options]
```

The model is fine-tuned on pairs sampled at random, with replacement, from the training files. Each optimiser
update sees `--batch-size × --grad-accum` examples, and `--steps` counts the updates.

- **LLMs:** LoRA adapters, on a 4-bit base by default (QLoRA). The loss is computed on the target only; prompt
  tokens are masked.
- **NLLB:** full fine-tuning by default, or LoRA with `--finetune lora`.

Options marked **LLM** apply to causal LLMs only. An option that does not fit the model is rejected before any
weights load (exit code 2).

## Training data

The training data is TSV: UTF-8 and tab-separated. Quotes are ordinary characters (no CSV quoting). Columns are
0-based indices, or names with `--header`.

| role | option | default | meaning |
|---|---|---|---|
| source | `--src-col` | `0` | source sentence |
| target | `--tgt-col` | `1` | reference translation |
| group | `--group-col` | – | conversation / document id. Contiguous rows with the same value form one conversation. Context (LLM) never crosses conversations. |
| train flag | `--train-flag-col` | – | `1` = training target; any other value = the row only provides context to its neighbours |
| rejected | `--rejected-col` | – | **LLM**: a worse translation for the optional preference loss (`-` or empty = none) |

```
مرحبا، كم سعر هذه التفاحات؟	Hello, how much are these apples?	market	1
الكيلو بعشرة دنانير.	Ten dinars a kilo.	market	1
```

- **Several files:** repeat `--train`. `FILE*N` up-samples a file N times:
  `--train general.tsv --train in_domain.tsv*4`. Each file and each copy is its own set of conversations.
- **Different column layouts:** use the YAML long form (see [recipes.md](recipes.md)):

  ```yaml
  train:
    - {path: a.tsv, upsample: 2, columns: {src: 0, tgt: 1, group: 2, train_flag: 3}}
    - {path: b.tsv, header: true, columns: {src: Text, tgt: Translation}}
  ```

- **Malformed rows:** a row with too few columns is an error that names the file and line.
- **Blank lines** are skipped.

## Options

### Model, data, languages

| option | default | description |
|---|---|---|
| `--model` | required | HF id or local directory |
| `--train FILE[*N]` | required | repeatable |
| `--header`, `--src-col`, `--tgt-col`, `--group-col`, `--train-flag-col`, `--rejected-col` | | see above |
| `--src-lang`, `--tgt-lang` | `Arabic`, `English` | a language name or a FLORES-200 code. LLMs see the name in the prompt; any free text works ("Iraqi Arabic", "Maltese (SMS style)"). NLLB needs a code, or a name the built-in table knows. `tune-mt infer --list-languages QUERY` lists them. |
| `--src-code`, `--tgt-code` | – | NLLB: explicit code when `--src-lang` is a custom name |
| `--direction` | `src2tgt` | `both` trains both directions (random per micro-batch) |
| `--normalize` | `default` | normalisation pipeline for both sides; see [normalization.md](normalization.md) |
| `--normalize-src`, `--normalize-tgt` | – | per-side pipelines |
| `--seed` | `1` | data sampling, dropout, context lengths |
| `--profile` | auto | force a model profile |

### Fine-tuning mode

| option | default | description |
|---|---|---|
| `--finetune` | `lora` (LLM), `full` (NLLB) | `full` is available for NLLB |
| `--quant` | `4bit` (LLM), `none` (NLLB) | `4bit`, `8bit` or `none`; quantisation requires LoRA |
| `--lora-r`, `--lora-alpha`, `--lora-dropout` | `16`, `16`, `0` | |
| `--lora-targets` | from the profile | LLM: `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`; NLLB: `q_proj,k_proj,v_proj,out_proj,fc1,fc2` |
| `--train-backend` | `auto` | **LLM**: `unsloth` (if installed and on CUDA) or `hf` (transformers + PEFT) |
| `--init-from DIR` | – | start a **new** run from existing weights: a LoRA adapter (its r/alpha are used) or an NLLB checkpoint. Typical for a second training stage. Not the same as `--resume`. |

### Prompt and context (LLM)

| option | default | description |
|---|---|---|
| `--prompt` | `default` | built-in template, or a YAML file with `system`, `user`, `user_with_context` (slots `{src_lang}`, `{tgt_lang}`, `{source}`, `{context}`). See `examples/13_custom_prompt.yaml`. |
| `--context-size K` | `0` | prepend up to K previous source sentences of the same conversation, marked as context not to translate |
| `--context-dynamic` | off | draw k from 0..K per example, so the model handles any amount of context |
| `--context-separator` | newline | |
| `--show-prompt` | | print one fully rendered training example (chat template applied, target marked) and exit |

### Optimisation

| option | LLM (LoRA) | NLLB full | NLLB LoRA |
|---|---|---|---|
| `--steps` | 1000 | 50000 | 20000 |
| `--batch-size` | 2 | 16 | 16 |
| `--grad-accum` | 32 | 1 | 1 |
| `--lr` | 1e-4 | 1e-5 | 2e-4 |
| `--warmup-steps` | 50 | 1000 | 500 |
| `--max-length` (LLM: prompt+target; NLLB: per side) | 1536 | 128 | 128 |
| `--max-grad-norm` (0 = off) | 1.0 | 0 | 1.0 |
| `--optimizer` | adamw8bit | adafactor | adamw |

- **Schedule:** linear warm-up, then a constant learning rate.
- **Weight decay:** `--weight-decay` (default 1e-3).
- **Preference loss (LLM):** `--cpo-weight W` (default 0 = off) and `--cpo-beta`. Rows with a rejected
  translation get a CPO/SimPO term added to the loss.
- **Failed micro-batches:** a micro-batch that fails (for example CUDA out of memory) skips that update with a
  warning; training continues.

### Checkpoints, resuming, logging

| option | default | description |
|---|---|---|
| `--output-dir` | required | the final model is written here |
| `--save-steps` | – | e.g. `250,500,750`: permanent snapshots `checkpoint-<step>/` |
| `--checkpoint-every N` | `250` | rolling checkpoint `last/` every N steps (overwritten atomically, deleted at the end); `0` disables |
| `--save-trainer-state` | `all` | `all`: every snapshot can be resumed from; `last`: snapshots keep only weights (saves disk for NLLB full) |
| `--resume [PATH]` | off | continue from the newest resumable checkpoint in the output directory (or PATH). If there is none, start a new run, so it is safe to always pass it. |
| `--resume-force` | off | resume even though settings changed |
| `--overwrite` | off | start again in a directory that already holds a run |
| `--average-saves` | – | e.g. `250,500`: after training, average these snapshots into `avg-250-500/` |
| `--log-every` | `50` / `1000` | console loss line |
| `--log-file` | `DIR/train_log.jsonl` | JSON lines: step, loss, lr, examples/s, GPU memory |
| `--no-progress` | | no progress bar |
| `--dry-run` | | read the data, print statistics and 3 examples, exit (no model is loaded) |
| `--print-config` | | print the resolved configuration as YAML and exit |
| `--config FILE` | | YAML config, repeatable; `recipe:NAME` for shipped recipes (`--list-recipes`). CLI flags win. |

## Output directory

```
runs/x/
  adapter_model.safetensors, adapter_config.json   (LoRA)  |  model*.safetensors, config.json  (NLLB full)
  tokenizer files, tune_mt.json                     final model (usable with tune-mt infer)
  trainer_state.json, optimizer.pt, scheduler.pt, rng_state.pt   so the finished run can be extended
  train_config.yaml                                 the resolved configuration
  train_log.jsonl
  checkpoint-250/ ...                               snapshots (--save-steps)
  last/                                             rolling checkpoint while training
  avg-250-500/                                      --average-saves
```

`tune_mt.json` records:
- the architecture, profile and base model;
- the fine-tuning mode;
- the languages;
- the normalisation pipelines;
- the prompt template and context settings;
- a run id.

## Resuming

- **Same examples on resume.** A resumable checkpoint stores the weights, the optimiser and scheduler state, and
  the random-number states that also drive data sampling. A resumed run therefore draws the same examples as an
  uninterrupted run would have. The losses match up to GPU non-determinism.
- **Writes are atomic.** Each checkpoint is written to `NAME.tmp/` and renamed when complete.
- **Settings you may change on resume:**
  - `--steps` (to extend a run);
  - `--save-steps`, `--checkpoint-every`, `--log-every`, `--average-saves`;
  - `--batch-size` / `--grad-accum`, as long as their product stays the same.

  Any other change (data, languages, learning rate, LoRA settings, prompt, normalisation…) is refused with a
  list of differences, unless you pass `--resume-force`.
- **Pre-emption:** on SIGTERM or SIGUSR1 the current step finishes, `last/` is written, and the process exits with
  code **75**. Resubmit the same command with `--resume`. With SGE, `qsub -notify` sends SIGUSR1 before a job is
  killed.

```bash
tune-mt train ... --output-dir runs/x --resume ; [ $? -eq 75 ] && echo "pre-empted, resubmit"
tune-mt train ... --output-dir runs/x --steps 2000 --resume     # extend a finished 1000-step run
```

## Exit codes

| code | meaning |
|---|---|
| 0 | success |
| 1 | runtime error |
| 2 | bad options or data |
| 4 | the model cannot do what was asked |
| 75 | pre-empted (resume) |
