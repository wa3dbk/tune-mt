"""TrainConfig / InferConfig: dataclasses shared by the library and the CLI.

Fields left as None get architecture-dependent defaults in `finalize()` (e.g. lr 1e-4 for LLM LoRA,
1e-5 for NLLB full fine-tuning). YAML keys are the field names; CLI flags are the same with dashes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

from . import languages
from .data import DataSource
from .errors import ConfigError

DEFAULT_SRC_LANG = "Arabic"
DEFAULT_TGT_LANG = "English"

# per (arch, finetune) defaults for fields left at None
_ARCH_DEFAULTS = {
    ("causal", "lora"): dict(steps=1000, batch_size=2, grad_accum=32, lr=1e-4, warmup_steps=50, max_length=1536,
                             optimizer="adamw8bit", quant="4bit", log_every=50, max_grad_norm=1.0),
    ("seq2seq", "full"): dict(steps=50000, batch_size=16, grad_accum=1, lr=1e-5, warmup_steps=1000, max_length=128,
                              optimizer="adafactor", quant="none", log_every=1000,
                              max_grad_norm=0.0),
    ("seq2seq", "lora"): dict(steps=20000, batch_size=16, grad_accum=1, lr=2e-4, warmup_steps=500, max_length=128,
                              optimizer="adamw", quant="none", log_every=1000,
                              max_grad_norm=1.0),
}

# may change when resuming
RESUME_MUTABLE = {"steps", "save_steps", "checkpoint_every", "log_every", "log_file", "average_saves",
                  "batch_size", "grad_accum", "resume", "resume_force", "overwrite", "dry_run", "callbacks",
                  "save_trainer_state", "progress", "train_backend"}


def _from_dict(cls, d: dict):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ConfigError(f"unknown option(s) for {cls.__name__}: {', '.join(unknown)}")
    return cls(**d)


@dataclass
class TrainConfig:
    model: str = ""
    train: list = field(default_factory=list)          # DataSource | "file*N" | dict
    output_dir: str = ""
    # columns (global; per-file `columns` override)
    header: bool = False
    src_col: str | int = 0
    tgt_col: str | int = 1
    group_col: str | int | None = None
    train_flag_col: str | int | None = None
    rejected_col: str | int | None = None
    # languages / text
    src_lang: str = DEFAULT_SRC_LANG
    tgt_lang: str = DEFAULT_TGT_LANG
    src_code: str | None = None
    tgt_code: str | None = None
    direction: str = "src2tgt"
    normalize: str | None = None          # sets both sides
    normalize_src: str | None = None
    normalize_tgt: str | None = None
    seed: int = 1
    # model / fine-tuning
    profile: str | None = None
    finetune: str | None = None           # lora | full
    quant: str | None = None              # 4bit | 8bit | none
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: list | None = None
    train_backend: str = "auto"           # unsloth | hf | auto (causal)
    init_from: str | None = None
    # prompt / context (causal)
    prompt: str | dict = "default"
    context_size: int = 0
    context_dynamic: bool = False
    context_separator: str = "\n"
    # optimisation
    steps: int | None = None
    batch_size: int | None = None
    grad_accum: int | None = None
    lr: float | None = None
    warmup_steps: int | None = None
    max_length: int | None = None
    max_grad_norm: float | None = None
    optimizer: str | None = None
    weight_decay: float = 1e-3
    cpo_weight: float = 0.0
    cpo_beta: float = 2.0
    # checkpoints / logging
    save_steps: list = field(default_factory=list)
    checkpoint_every: int = 250
    save_trainer_state: str = "all"       # all | last
    resume: bool | str = False            # False | True (latest) | path
    resume_force: bool = False
    overwrite: bool = False
    average_saves: list = field(default_factory=list)
    log_every: int | None = None
    log_file: str | None = None
    dry_run: bool = False
    progress: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return _from_dict(cls, d)

    @classmethod
    def from_yaml(cls, *paths, **overrides) -> "TrainConfig":
        d = {}
        for p in paths:
            d.update(load_yaml(p))
        d.update(overrides)
        return cls.from_dict(d)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["train"] = [DataSource.parse(s).to_dict() for s in self.train]
        return d

    def finalize(self, info) -> "TrainConfig":
        """Validate against the resolved model (profiles.ModelInfo) and fill architecture defaults.
        Returns a new config; the original is untouched."""
        c = dataclasses.replace(self)
        prof = info.profile
        arch = prof.arch
        if not c.model:
            raise ConfigError("--model is required")
        if not c.output_dir:
            raise ConfigError("--output-dir is required")
        if not c.train:
            raise ConfigError("--train is required")
        c.train = [DataSource.parse(s) for s in c.train]
        c.finetune = c.finetune or prof.default_finetune
        if c.finetune not in prof.finetune_modes:
            raise ConfigError(f"--finetune {c.finetune} is not supported for {prof.name} "
                              f"(supported: {', '.join(prof.finetune_modes)})")
        for k, v in _ARCH_DEFAULTS[(arch, c.finetune)].items():
            if getattr(c, k) is None:
                setattr(c, k, v)
        if c.quant not in ("4bit", "8bit", "none"):
            raise ConfigError(f"--quant must be 4bit, 8bit or none (got {c.quant})")
        if c.finetune == "full" and c.quant != "none":
            raise ConfigError("quantisation (--quant 4bit/8bit) requires --finetune lora")
        if c.direction not in ("src2tgt", "both"):
            raise ConfigError("--direction must be src2tgt or both")
        if arch == "seq2seq":
            for opt, bad in (("context_size", c.context_size > 0), ("cpo_weight", c.cpo_weight > 0),
                             ("rejected_col", c.rejected_col is not None), ("context_dynamic", c.context_dynamic)):
                if bad:
                    raise ConfigError(f"--{opt.replace('_', '-')} is only supported for causal LLMs "
                                      f"(model {c.model} is seq2seq)")
            if c.prompt not in ("default", None):
                raise ConfigError("--prompt is only used by causal LLMs")
        if c.cpo_weight > 0 and c.rejected_col is None and not any(
                "rejected" in s.columns for s in c.train):
            raise ConfigError("--cpo-weight > 0 needs --rejected-col")
        if c.train_backend not in ("auto", "unsloth", "hf"):
            raise ConfigError("--train-backend must be auto, unsloth or hf")
        if c.save_trainer_state not in ("all", "last"):
            raise ConfigError("--save-trainer-state must be all or last")
        c.save_steps = sorted({int(s) for s in _as_list(c.save_steps)})
        c.average_saves = sorted({int(s) for s in _as_list(c.average_saves)})
        missing = [s for s in c.average_saves if s not in c.save_steps]
        if missing:
            raise ConfigError(f"--average-saves {missing} must also be in --save-steps")
        if c.average_saves and len(c.average_saves) < 2:
            raise ConfigError("--average-saves needs at least two steps")
        c.lora_targets = _as_list(c.lora_targets) or list(prof.lora_targets)
        if c.normalize is not None:
            c.normalize_src = c.normalize_src or c.normalize
            c.normalize_tgt = c.normalize_tgt or c.normalize
        c.normalize_src = c.normalize_src or "default"
        c.normalize_tgt = c.normalize_tgt or "default"
        languages.resolve(c.src_lang, arch, c.src_code)
        languages.resolve(c.tgt_lang, arch, c.tgt_code)
        if c.log_file is None:
            c.log_file = str(Path(c.output_dir) / "train_log.jsonl")
        return c


@dataclass
class InferConfig:
    model: str = ""
    input: str = ""
    output: str = ""
    input_format: str = "text"            # text | tsv
    header: bool = False
    src_col: str | int = 0
    group_col: str | int | None = None
    need_col: str | int | None = None
    group_file: str | None = None
    need_file: str | None = None
    if_exists: str = "error"              # error | skip | overwrite
    src_lang: str | None = None           # None -> from tune_mt.json, else Arabic
    tgt_lang: str | None = None
    src_code: str | None = None
    tgt_code: str | None = None
    prompt: str | dict | None = None
    normalize: str | None = None
    profile: str | None = None
    context_size: int = 0
    context_separator: str | None = None
    decoding: str = "auto"                # auto | greedy | beam | sample
    num_beams: int = 4
    num_samples: int = 1
    epsilon: float = 0.02
    temperature: float = 1.0
    max_new_tokens: str | int | None = None   # int or "A+Bx"
    max_input_length: int | str = "auto"
    batch_size: int | str = "auto"
    backend: str = "auto"                 # auto | unsloth | hf
    quant: str | None = None
    ref: list = field(default_factory=list)
    metrics: str = "bleu,chrf++"
    seed: int = 1
    progress: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "InferConfig":
        return _from_dict(cls, d)


def _as_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    if isinstance(v, int):
        return [v]
    return list(v)


def load_yaml(path) -> dict:
    import yaml
    p = str(path)
    if p.startswith("recipe:"):
        name = p.split(":", 1)[1]
        rp = Path(__file__).parent / "recipes" / f"{name}.yaml"
        if not rp.is_file():
            raise ConfigError(f"unknown recipe {name!r}; available: {', '.join(list_recipes())}")
        p = str(rp)
    if not Path(p).is_file():
        raise ConfigError(f"config file not found: {p}")
    d = yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}
    if not isinstance(d, dict):
        raise ConfigError(f"{p}: a config file must be a mapping")
    return {k.replace("-", "_"): v for k, v in d.items()}


def list_recipes() -> list[str]:
    return sorted(p.stem for p in (Path(__file__).parent / "recipes").glob("*.yaml"))
