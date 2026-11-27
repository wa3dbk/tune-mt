# Python library

Everything the CLI does is available from `import tune_mt as tm`. The CLI is a thin layer over these functions.
Importing `tune_mt` does not import torch; that happens when a model is loaded. Progress and messages go
through the `logging` module (logger `"tune_mt"`). Pass `progress=False` to hide progress bars.

## Training

```python
import tune_mt as tm

cfg = tm.TrainConfig(
    model="unsloth/gemma-3-12b-it-unsloth-bnb-4bit",
    train=[
        tm.DataSource("data/general.tsv", columns={"src": 0, "tgt": 1, "group": 2}),
        tm.DataSource("data/in_domain.tsv", upsample=4, columns={"src": 0, "tgt": 1, "group": 2}),
    ],
    src_lang="Iraqi Arabic", tgt_lang="English",
    context_size=10, context_dynamic=True,
    steps=1000, save_steps=[250, 500, 1000], average_saves=[250, 500],
    output_dir="runs/g12",
)
result = tm.train(cfg, resume=True)
result.checkpoints      # {250: Path('runs/g12/checkpoint-250'), ...}
result.averaged         # Path('runs/g12/avg-250-500')
result.final_dir        # Path('runs/g12')
```

- **Fields:** `TrainConfig` fields are the CLI options with underscores. Fields left as `None` get
  architecture-dependent defaults (see [train.md](train.md)).
- **YAML configs:** `tm.TrainConfig.from_yaml("recipe.yaml", steps=2000)` loads a YAML config and applies
  keyword overrides. `"recipe:llm-stage2"` loads a shipped recipe.
- **`train` entries:** each one can be a `DataSource`, a path, a `"path*N"` string, or a dict
  `{"path", "upsample", "columns", "header"}`.
- **`resume`:**
  - `resume=True` continues from the newest resumable checkpoint, or starts fresh if there is none;
  - `resume="path/to/checkpoint"` continues from that checkpoint;
  - to extend a finished run, raise `cfg.steps` and call `tm.train(cfg, resume=True)` again.
- **Pre-emption:** `tm.Preempted` (exit code 75) is raised after a SIGTERM / SIGUSR1 has saved `last/`.

Callbacks:

```python
class Monitor(tm.Callback):
    def on_log(self, step, metrics):     # metrics: step, loss, lr, examples_per_s, gpu_mem_gb
        print(step, metrics["loss"])
    def on_save(self, step, path): ...
    def on_end(self, result): ...

tm.train(cfg, callbacks=[Monitor()])
```

## Inference

```python
with tm.Translator.load("runs/g12/checkpoint-500", context_size=20, batch_size="auto") as tr:
    out = tr.translate(lines, groups=conv_ids)           # list[str], aligned with lines
    out = tr.translate(lines, need=[True, False, ...])   # False lines: empty output, still used as context
    samples = tr.sample(lines, n=8)                       # list[list[str]]
    tr.translate_file("dev.ar", "dev.en", group_file="dev.groups", refs=["dev.ref"], if_exists="skip")
    print(tr.settings())                                  # resolved backend, languages, normalisation, ...
```

- **Keyword arguments:** `Translator.load(model, **kwargs)` accepts any `InferConfig` field, for example
  `src_lang`, `tgt_lang`, `normalize`, `decoding`, `num_beams`, `max_new_tokens`, `backend` or `quant`.
- **Loading:** the model is loaded once, and `close()` (or the `with` block) frees GPU memory.
- **Resuming:** `translate(..., partial="out.partial")` appends finished lines to that file and resumes from it.

## Helpers

```python
tm.average_checkpoints(["runs/g12/checkpoint-250", "runs/g12/checkpoint-500"], out="runs/g12/avg",
                       weights=[0.5, 0.5])

res = tm.score({"a": hyps_a, "b": hyps_b}, refs=[ref1, ref2], metrics="bleu,chrf++",
               subsets={"first_half": list(range(500))}, paired_bs=1000)
res["systems"]["a"]["all"]["bleu"]["score"]
res["paired_bs"]["systems"]["b"]["bleu"]          # {"delta": ..., "p_value": ...}

best, report = tm.mbr.select([hyps_a, hyps_b, hyps_c], utility="bleu", names=["a", "b", "c"])
report["picks"]                                    # {"a": 812, "b": 402, "c": 337}
```

## Normalisation, languages, profiles

```python
tm.normalize.Pipeline.parse("default,+arabic-light")("نَصّ")
tm.normalize.register("my-step")(lambda s: s.replace("ى", "ي"))
tm.normalize.available()

tm.languages.resolve("Iraqi Arabic", "seq2seq")   # ('Iraqi Arabic', 'acm_Arab')
tm.languages.table("arabic")

info = tm.profiles.inspect("unsloth/gemma-3-27b-it-unsloth-bnb-4bit")
info.profile.name, info.arch, info.is_adapter
```

## Errors

All exceptions derive from `tm.TuneMTError`:

| exception | exit code | raised when |
|---|---|---|
| `ConfigError` | 2 | options or data are wrong; always raised before any weights load |
| `OutputExistsError` | 3 | the output exists and `if_exists="error"` |
| `IncompatibleError` | 4 | the model cannot do what was asked |
| `Preempted` | 75 | training was stopped by a signal |
