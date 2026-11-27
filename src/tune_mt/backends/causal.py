"""Loading decoder-only LLMs for LoRA training and for inference (Unsloth or transformers + PEFT)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from ..errors import ConfigError, IncompatibleError
from ..prompts import ensure_chat_template

log = logging.getLogger("tune_mt")


def unsloth_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("unsloth") is not None
    except Exception:
        return False


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes", "on")


def local_snapshot(name: str) -> str:
    """In offline mode, map a Hub id to its local cache directory (Unsloth queries the Hub for any name that is
    not a local directory, even with HF_HUB_OFFLINE=1)."""
    if Path(name).is_dir() or not _offline():
        return name
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(name, local_files_only=True)
    except Exception:
        return name


def _unsloth_infer_name(info) -> str:
    # adapter dirs are local, and Unsloth then loads their base from the cache without querying the Hub
    return info.model if info.is_adapter else local_snapshot(info.model)


def pick_backend(requested: str, purpose: str, profile, quant: str, beam: bool = False) -> str:
    import torch
    if requested == "auto":
        if beam:
            backend = "hf"
        else:
            backend = "unsloth" if (unsloth_available() and torch.cuda.is_available()) else "hf"
    else:
        backend = requested
    if backend == "unsloth" and not unsloth_available():
        raise ConfigError("backend 'unsloth' requested but unsloth is not installed")
    if backend == "unsloth" and beam:
        raise IncompatibleError("beam search does not work with Unsloth's fast inference; use --backend hf")
    if backend == "hf" and quant != "none" and not profile.hf_backend_4bit_ok and purpose == "infer":
        raise IncompatibleError(
            f"profile {profile.name}: a quantised checkpoint cannot be decoded with the HF backend "
            f"(transformers fails on these Unsloth 4-bit weights). Use greedy/sampling with --backend unsloth.")
    return backend


def _unwrap(tokenizer, profile):
    if hasattr(tokenizer, "tokenizer") and not hasattr(tokenizer, "convert_tokens_to_ids"):
        tokenizer = tokenizer.tokenizer  # multimodal processor (Gemma 3): keep the text tokenizer
    return tokenizer


def _bnb_config(quant, base_cfg):
    import torch
    from transformers import BitsAndBytesConfig
    if quant == "none" or base_cfg.get("quantization_config"):
        return None  # pre-quantised checkpoints carry their own config
    if quant == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.bfloat16)
    return BitsAndBytesConfig(load_in_8bit=True)


def _hf_model_class(profile):
    import transformers
    return getattr(transformers, profile.hf_model_class)


def _lora_targets_for(profile, targets, backend):
    if backend == "hf" and profile.name == "gemma3":
        # Gemma3ForConditionalGeneration also has a vision tower with q_proj/fc1...: restrict to the LM
        return r".*language_model.*\.(" + "|".join(targets) + r")$"
    return list(targets)


def load_adapter_weights(model, adapter_dir):
    """Load a saved LoRA adapter's weights into an already-wrapped PEFT model (same r / targets)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    unexp = list(getattr(res, "unexpected_keys", []) or [])
    miss = [k for k in (getattr(res, "missing_keys", []) or []) if "lora_" in k]
    if unexp or miss:
        raise IncompatibleError(f"adapter {adapter_dir} does not match the model: "
                                f"{len(unexp)} unexpected, {len(miss)} missing LoRA tensors")
    log.info("loaded %d adapter tensors from %s", len(sd), adapter_dir)


def adapter_rank(adapter_dir):
    acfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    return acfg["r"], acfg["lora_alpha"]


def load_for_train(cfg, info, backend):
    """Return (model, tokenizer) with fresh LoRA adapters attached (weights loaded later if init/resume)."""
    import torch
    prof = info.profile
    if backend == "unsloth":
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=local_snapshot(info.base_model), max_seq_length=cfg.max_length, dtype=None,
            load_in_4bit=cfg.quant == "4bit", load_in_8bit=cfg.quant == "8bit")
        tokenizer = _unwrap(tokenizer, prof)
        model = FastLanguageModel.get_peft_model(
            model, r=cfg.lora_r, target_modules=list(cfg.lora_targets), lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout, bias="none", use_gradient_checkpointing="unsloth",
            random_state=cfg.seed)
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoTokenizer
        mcls = _hf_model_class(prof)
        q = _bnb_config(cfg.quant, info.config)
        model = mcls.from_pretrained(info.base_model, torch_dtype=torch.bfloat16, device_map={"": 0},
                                     **({"quantization_config": q} if q else {}))
        if cfg.quant != "none" or info.config.get("quantization_config"):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
                          target_modules=_lora_targets_for(prof, cfg.lora_targets, backend), task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
        tokenizer = _unwrap(AutoTokenizer.from_pretrained(info.base_model), prof)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    if ensure_chat_template(tokenizer, prof.chat_template_fallback):
        log.info("tokenizer had no chat template; installed the ChatML fallback")
    return model, tokenizer


def load_for_infer(info, backend, quant, max_seq_length):
    import torch
    prof = info.profile
    if backend == "unsloth":
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=_unsloth_infer_name(info), max_seq_length=max_seq_length, dtype=None,
            load_in_4bit=quant == "4bit", load_in_8bit=quant == "8bit")
        FastLanguageModel.for_inference(model)
        tokenizer = _unwrap(tokenizer, prof)
    else:
        from transformers import AutoTokenizer
        mcls = _hf_model_class(prof)
        base_cfg = info.config
        q = _bnb_config(quant, base_cfg)
        model = mcls.from_pretrained(info.base_model, device_map={"": 0} if torch.cuda.is_available() else None,
                                     torch_dtype=torch.bfloat16, **({"quantization_config": q} if q else {}))
        if info.is_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, info.model)
        model.eval()
        tok_src = info.model if (Path(info.model) / "tokenizer_config.json").is_file() else info.base_model
        tokenizer = _unwrap(AutoTokenizer.from_pretrained(tok_src), prof)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    ensure_chat_template(tokenizer, prof.chat_template_fallback)
    return model, tokenizer
