"""Model profiles: per-family quirks, resolved from the model config without loading weights."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from .errors import ConfigError
from .prompts import CHATML_TEMPLATE

LLM_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NLLB_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


@dataclass
class Profile:
    name: str
    arch: Literal["causal", "seq2seq"]
    model_types: tuple = ()
    train_autocast_bf16: bool = False
    unwrap_processor: bool = False
    hf_model_class: str = "AutoModelForCausalLM"
    hf_backend_4bit_ok: bool = True
    chat_template_fallback: str | None = CHATML_TEMPLATE
    chat_template_kwargs: dict = field(default_factory=dict)
    lora_targets: tuple = LLM_LORA_TARGETS
    finetune_modes: tuple = ("lora",)
    default_finetune: str = "lora"
    default_decoding: str = "greedy"
    notes: str = ""

    def to_dict(self):
        d = asdict(self)
        d["chat_template_fallback"] = "chatml" if self.chat_template_fallback else None
        return d


_PROFILES: dict[str, Profile] = {}


def register(p: Profile):
    _PROFILES[p.name] = p
    return p


register(Profile(
    name="gemma3", arch="causal", model_types=("gemma3", "gemma3_text"),
    train_autocast_bf16=True, unwrap_processor=True,
    hf_model_class="Gemma3ForConditionalGeneration", hf_backend_4bit_ok=False,
    notes="bf16 autocast in training; 4-bit Unsloth checkpoints only decode with the Unsloth backend"))
register(Profile(name="qwen2", arch="causal", model_types=("qwen2",),
                 notes="ChatML template installed when missing"))
register(Profile(name="qwen3", arch="causal", model_types=("qwen3",),
                 chat_template_kwargs={"enable_thinking": False},
                 notes="thinking mode disabled in the chat template"))
register(Profile(name="mistral", arch="causal", model_types=("mistral", "mistral3"),
                 train_autocast_bf16=True))
register(Profile(name="generic-causal", arch="causal", model_types=(),
                 notes="fallback for any AutoModelForCausalLM"))
register(Profile(
    name="nllb", arch="seq2seq", model_types=("m2m_100", "nllb_moe"),
    hf_model_class="AutoModelForSeq2SeqLM", chat_template_fallback=None,
    lora_targets=NLLB_LORA_TARGETS, finetune_modes=("full", "lora"), default_finetune="full",
    default_decoding="beam", notes="FLORES codes, forced BOS language token"))


def get(name: str) -> Profile:
    if name not in _PROFILES:
        raise ConfigError(f"unknown profile {name!r}; known: {', '.join(_PROFILES)}")
    return _PROFILES[name]


def all_profiles() -> list[Profile]:
    return list(_PROFILES.values())


def load_profile_file(path) -> Profile:
    """Register a profile from YAML (keys = Profile fields)."""
    import yaml
    d = yaml.safe_load(Path(path).read_text())
    for k in ("model_types", "lora_targets", "finetune_modes"):
        if k in d:
            d[k] = tuple(d[k])
    if d.get("chat_template_fallback") == "chatml":
        d["chat_template_fallback"] = CHATML_TEMPLATE
    return register(Profile(**d))


# ---------------------------------------------------------------------------- model inspection

def _read_json_from(model: str, filename: str) -> dict | None:
    p = Path(model)
    if p.is_dir():
        f = p / filename
        return json.loads(f.read_text()) if f.is_file() else None
    try:
        from huggingface_hub import hf_hub_download
        return json.loads(Path(hf_hub_download(model, filename)).read_text())
    except Exception:
        return None


@dataclass
class ModelInfo:
    model: str                 # what the user passed
    base_model: str            # the base weights (differs from `model` for LoRA dirs)
    is_adapter: bool
    model_type: str
    config: dict
    tune_mt: dict | None       # tune_mt.json if the dir was written by tune-mt
    profile: Profile

    @property
    def arch(self):
        return self.profile.arch

    def approx_params(self) -> float:
        c = self.config.get("text_config", self.config)
        h = c.get("hidden_size") or c.get("d_model") or 0
        n = c.get("num_hidden_layers") or (c.get("encoder_layers", 0) + c.get("decoder_layers", 0)) or 0
        v = c.get("vocab_size") or 0
        return 12 * n * h * h + v * h


def _hub_tune_mt_snapshot(model: str) -> str | None:
    """A Hub repo published from a tune-mt checkpoint (it holds tune_mt.json): download it and return the local
    snapshot, so that its training settings are used and it loads like a local checkpoint. Otherwise None."""
    if model.count("/") != 1 or model.startswith((".", "/", "~")):
        return None
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
        hf_hub_download(model, "tune_mt.json")
        return snapshot_download(model)
    except Exception:
        return None


def inspect(model: str, profile: str | None = None) -> ModelInfo:
    model = str(model).rstrip("/") if Path(str(model)).is_dir() else str(model)
    if not Path(model).is_dir():
        model = _hub_tune_mt_snapshot(model) or model
    tm = _read_json_from(model, "tune_mt.json") if Path(model).is_dir() else None
    acfg = _read_json_from(model, "adapter_config.json")
    base = acfg["base_model_name_or_path"] if acfg else model
    cfg = _read_json_from(model, "config.json") if not acfg else None
    if cfg is None:
        cfg = _read_json_from(base, "config.json")
    if cfg is None:
        raise ConfigError(f"cannot read config.json for {model!r} (base {base!r}): not a local model dir and "
                          f"not downloadable from the Hugging Face Hub")
    mtype = cfg.get("model_type", "")
    if profile:
        prof = get(profile)
    elif tm and tm.get("profile") in _PROFILES:
        prof = get(tm["profile"])
    else:
        prof = next((p for p in _PROFILES.values() if mtype in p.model_types), None)
        if prof is None:
            arch = cfg.get("architectures") or []
            if cfg.get("is_encoder_decoder"):
                raise ConfigError(f"model type {mtype!r} is an encoder-decoder without a profile; only NLLB "
                                  f"(m2m_100) is supported as seq2seq")
            prof = get("generic-causal")
    return ModelInfo(model=model, base_model=base, is_adapter=acfg is not None, model_type=mtype,
                     config=cfg, tune_mt=tm, profile=prof)
