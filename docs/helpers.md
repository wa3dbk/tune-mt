# Helpers: `average`, `score`, `mbr`, `mbr-select`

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
- Samples help most as **extra candidates in a system combination**: give `--hyp` for the systems and
  `--hyp-glob` for the samples. On Alexandria, MBR over 8 samples of one model was level with greedy decoding.
  Adding the same samples to the 7 systems raised the combination by +1.0 chrF++.
- **Try both utilities.** Sentence BLEU is the usual choice when the final metric is BLEU. On Alexandria,
  however, the chrF++ utility was better on both chrF++ and BLEU.
- The cost is quadratic in the pool size: (candidates × evidence) sentence scores per line. 23 candidates on
  14k lines take about 50 min on one CPU core.

## `tune-mt mbr-select`

```
tune-mt mbr-select --hyp NAME=DEV_FILE ... --ref DEV_REF \
  [--test-hyp NAME=TEST_FILE ... --test-ref TEST_REF --out TEST_OUT] [options]
tune-mt mbr-select --hyp-list pool.tsv --ref dev.en --test-ref test.en --out test.mbr-select.en
```

Chooses which systems to combine by MBR with **greedy forward ensemble selection** (Caruana et al., 2004,
*Ensemble selection from libraries of models*). Each system is given on a dev set with references, and
optionally on a test set:
1. Start from the `--init` best single systems on dev.
2. At each step, add the system whose addition gives the best corpus `--metric` of the MBR output on dev. With
   replacement (the default), a system can be added again, which raises its weight as evidence.
3. Repeat until `--max-size` members, recording every step: this is the **selection curve**.
4. The selected ensemble is the earliest step with the best dev score, or the step of `--size` members.

With `--test-hyp`, the ensemble of every step is also applied to the test set: the curve gets a test column,
and `--out` holds the test MBR output of the selected ensemble. Applying an ensemble to the test set is
weighted MBR: its members are the candidates, and each member is weighted by its count as evidence. This gives
the same output as `tune-mt mbr --hyp` for the members with `--weights` set to their counts.

On Alexandria (7 fine-tuned systems, dev = 1,116 turns, chrF++), the output looks like this, shortened:

```
single systems (dev):  gemma3-27b 65.20  gemma3-12b 63.22  qwen2.5-14b 60.82  mistral-24b 60.54  ...
step size  added              dev    test  members
   1    1  gemma3-27b       65.20   65.96  gemma3-27b
   2    2  gemma3-12b       64.43   65.63  gemma3-12b gemma3-27b
   3    3  nllb-1.3b-lora   65.56   66.37  gemma3-12b gemma3-27b nllb-1.3b-lora
   4    4  qwen2.5-14b      66.08   66.55  gemma3-12b gemma3-27b qwen2.5-14b nllb-1.3b-lora
   5    5  mistral-24b      66.25   66.77  gemma3-12b gemma3-27b qwen2.5-14b mistral-24b nllb-1.3b-lora
   6    6  nllb-1.3b-lora   66.06   66.67  gemma3-12b gemma3-27b qwen2.5-14b mistral-24b nllb-1.3b-lorax2
 ...
  20   20* qwen2.5-14b      66.31   66.71  gemma3-12bx4 gemma3-27bx3 qwen2.5-14bx4 mistral-24bx4 nllb-1.3b-lorax5
selected: step 20 (chrf++ on dev), members {"gemma3-12b": 4, "gemma3-27b": 3, ...}
```

The best addition is taken even when it lowers the dev score. The second member always does here, because MBR
between 2 systems is a poor consensus. Re-adding the only member is skipped, since it changes nothing; without
this rule the curve would stay at the best single system.

| option | default | description |
|---|---|---|
| `--hyp NAME=FILE` | | a system on the dev set (at least 2) |
| `--hyp-list FILE` | | TSV: name, dev file, test file (optional); one system per line |
| `--ref FILE` | | dev reference (repeatable) |
| `--test-hyp NAME=FILE` | | the same systems on the test set, matched by name |
| `--test-ref FILE` | | test reference: adds the test column to the curve |
| `--out FILE` | | test MBR output of the selected ensemble |
| `--utility` | `bleu` | MBR utility, as in `mbr` |
| `--metric` | `chrf++` | corpus metric maximised on dev: `bleu`, `chrf` or `chrf++` |
| `--max-size N` | 20 | ensemble size where the curve stops |
| `--init N` | 1 | start from the N best single systems (sorted initialisation) |
| `--no-replacement` | | add each system at most once; the curve then stops at the number of systems |
| `--size N` | | use the ensemble of N members instead of the best one on dev |
| `--curve FILE` | | TSV: step, size, added system, dev score, test score, members (JSON) |
| `--report FILE` | | JSON: single-system dev scores, the curve, the selection |

The pairwise sentence utilities are computed once per set, so each step of the curve takes well under a
second. The dev set should not be the set used to pick checkpoints, or the dev curve will be optimistic. The
test column shows how well the selection generalises.
