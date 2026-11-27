# Text normalisation

Normalisation is **on by default**. It is applied to the source and target of every training pair, and to every
input line (including context lines) at inference. The pipeline used in training is saved in the checkpoint's
`tune_mt.json`, so `tune-mt infer` applies the same steps automatically.

## Steps

| step | in `default` | what it does |
|---|---|---|
| `moses-punct` | yes | Moses punctuation normaliser: quotes, dashes, spaces around punctuation |
| `strip-nonprintable` | yes | control / format / unassigned Unicode characters (categories C*) become spaces (e.g. zero-width spaces, RTL marks) |
| `nfkc` | yes | Unicode NFKC: presentation forms (e.g. Arabic ligatures ﻻ), full-width characters |
| `collapse-spaces` | | runs of whitespace become one space, then the ends are stripped |
| `arabic-light` | | removes Arabic diacritics (harakat), Quranic marks and tatweel |
| `lowercase` | | lowercases |

## The spec syntax

The same syntax is used by `--normalize`, `--normalize-src`, `--normalize-tgt`, the YAML `normalize:` key and
`tm.normalize.Pipeline.parse`. It is a comma-separated list read from left to right:

| spec | pipeline |
|---|---|
| `default` | `moses-punct,strip-nonprintable,nfkc` |
| `none` | no normalisation |
| `nfkc,collapse-spaces` | exactly these steps |
| `default,+arabic-light` | default plus a step (the `+` is optional) |
| `default,-moses-punct` | default without a step |
| `default,mypkg.text:clean` | default plus your own function (`module:function`, `str -> str`) |

## Inspect

The following prints the pipeline and the first N lines it changes, before and after, without loading a model:

```bash
tune-mt infer --model MODEL --input dev.ar --show-normalization 10
tune-mt infer --model MODEL --input dev.ar --show-normalization 10 --normalize default,+arabic-light
```

During training, `tune-mt train ... --dry-run` prints three examples after normalisation.

## Disable

```bash
tune-mt train ... --normalize none                 # train without normalisation
tune-mt infer ... --normalize none                 # decode without it
```

If the checkpoint was trained with a different pipeline, `infer` prints a warning. A mismatch between training
and inference usually costs a little quality. `examples/06_infer_without_normalization.sh` runs both and scores
them.

## Different pipelines per side

```bash
tune-mt train ... --normalize-src "default,+arabic-light" --normalize-tgt default
```

At inference only the source pipeline is used.

## Your own steps

Write any function that takes and returns a string:

```python
# my_norm.py
def unify_alef(text: str) -> str:
    return text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
```

```bash
PYTHONPATH=. tune-mt train ... --normalize default,my_norm:unify_alef
PYTHONPATH=. tune-mt infer --model runs/x ...       # reuses default,my_norm:unify_alef from tune_mt.json
```

Custom steps are stored by import path, so the module must be importable at inference time. If it isn't, the run
stops with an error.

In Python, register a step under a short name:

```python
import tune_mt as tm

@tm.normalize.register("unify-alef")
def unify_alef(s):
    return s.replace("أ", "ا").replace("إ", "ا")

pipe = tm.normalize.Pipeline.parse("default,unify-alef")
print(pipe.spec, pipe("إذا"))
```

A name registered from Python exists only in that Python process. To use the step from the command line, use
the `module:function` form.
