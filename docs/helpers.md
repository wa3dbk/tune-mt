# Helpers: `average`, `score`, `mbr`

None of the helpers needs a GPU.

## `tune-mt average`

```
tune-mt average CKPT1 CKPT2 [...] --out DIR [--weights 0.5,0.5] [--allow-different-runs]
```

Averages the weights of several checkpoints. This is usually a few snapshots of the same run, for example
`checkpoint-250` and `checkpoint-500`. The result is often slightly better and more robust than either snapshot.

- **LoRA adapters:** `lora_A` and `lora_B` are averaged separately. All adapters must share the base model, rank
  and target modules.
- **Full models (NLLB):** every tensor is averaged in float32 and written back in its original dtype (float32,
  float16 or bfloat16). Sharded checkpoints are supported.
- **Weights:** `--weights` sets a weight per checkpoint (normalised to sum 1).
- **Mixing runs:** checkpoints with different `run_id`s are refused unless you pass `--allow-different-runs`.
- **Output:** tokenizer and config files are copied. `tune_mt.json` records the sources under `averaged_from`.
- **Resources:** tensors are memory-mapped and written one at a time.

During training, `--save-steps 250,500,750 --average-saves 250,500` produces `avg-250-500/` automatically.

## `tune-mt score`

```
tune-mt score --hyp [NAME=]FILE [--hyp ...] --ref FILE [--ref ...] [options]
```

| option | default | description |
|---|---|---|
| `--metrics` | `bleu,chrf++` | any of `bleu`, `chrf`, `chrf++`, `ter` (sacreBLEU) |
| `--ref` | | repeatable: multi-reference scoring |
| `--tokenize`, `--lowercase` | `13a`, off | sacreBLEU options |
| `--subset NAME=FILE` | | repeatable; FILE holds 0/1 flags (one per line) or 1-based line numbers. Each subset is scored separately, e.g. two halves of a dev set. |
| `--exclude-lines FILE` | | lines dropped from every score (same file formats) |
| `--paired-bs [N]` | off | paired bootstrap resampling (default 1000 samples) of every system against the first `--hyp`. Prints the difference and a p-value. |
| `--format` | `table` | `table`, `tsv` or `json` (adds the sacreBLEU signatures) |

The `len` column is the hypothesis/reference length ratio (BLEU). A system whose line count differs from the
references is an error; nothing is truncated silently.

```
$ tune-mt score --hyp a=sysA.txt --hyp b=sysB.txt --ref ref1.txt --ref ref2.txt --subset part1=part1.lines --paired-bs
system  subset  lines   bleu  chrf++    len
a       all      1000  27.41   51.20  1.031
a       part1     500  26.95   50.88  1.027
b       all      1000  27.83   51.62  1.044
b       part1     500  27.10   51.01  1.040
b vs a  p-value  1000  +0.42 p=0.041  +0.42 p=0.012
```
(illustrative numbers)

## `tune-mt mbr`

```
tune-mt mbr --out OUT --hyp [NAME=]FILE --hyp ... [options]     # system combination
tune-mt mbr --out OUT --hyp-glob 'out.txt.s*'                   # MBR over N samples of one system
```

For each line, MBR picks the candidate with the highest average utility against the other candidates. That is
the candidate the pool agrees with most. A candidate is never compared with itself.

| option | default | description |
|---|---|---|
| `--hyp`, `--hyp-list FILE`, `--hyp-glob PATTERN` | | the candidate pool (at least 3) |
| `--evidence FILE` | the candidates | repeatable: a separate pool of pseudo-references |
| `--utility` | `bleu` | sentence BLEU (effective order), `chrf` or `chrf++` |
| `--weights` | uniform | one weight per evidence system |
| `--report FILE` | | JSON: picks per system, the chosen system and expected utility per line |
| `--ref FILE` | | also score the result and every candidate |

Practical notes:
- Combining **different systems**, especially from different model families, usually helps more than
  combining samples of one model.
- **Sentence-BLEU utility** often beats chrF++ when the final metric is BLEU.
