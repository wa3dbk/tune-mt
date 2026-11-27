"""Loading NLLB (M2M-100 architecture) for full or LoRA fine-tuning and for inference."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("tune_mt")


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _tokenizer(path_candidates):
    from transformers import NllbTokenizer
    for p in path_candidates:
        if p and (not Path(p).is_dir() or (Path(p) / "sentencepiece.bpe.model").is_file()):
            return NllbTokenizer.from_pretrained(p)
    raise FileNotFoundError(f"no NLLB tokenizer in {path_candidates}")


def _bnb(quant):
    import torch
    from transformers import BitsAndBytesConfig
    if quant == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16)
    if quant == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_for_train(cfg, info, weights_from=None):
    """Full: load weights from `weights_from` (init/resume checkpoint) or the base model.
    LoRA: load the base model and attach fresh adapters (weights loaded later if init/resume)."""
    from transformers import AutoModelForSeq2SeqLM
    dev = device()
    if cfg.finetune == "full":
        src = weights_from or info.base_model
        model = AutoModelForSeq2SeqLM.from_pretrained(src).to(dev)
        tok = _tokenizer([src, info.base_model])
        return model, tok
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    q = _bnb(cfg.quant)
    if q:
        model = AutoModelForSeq2SeqLM.from_pretrained(info.base_model, quantization_config=q, device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(info.base_model).to(dev)
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, bias="none",
                      target_modules=list(cfg.lora_targets), task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(model, lcfg)
    return model, _tokenizer([info.base_model])


def load_for_infer(info, quant):
    from transformers import AutoModelForSeq2SeqLM
    dev = device()
    if info.is_adapter:
        from peft import PeftModel
        q = _bnb(quant)
        if q:
            base = AutoModelForSeq2SeqLM.from_pretrained(info.base_model, quantization_config=q, device_map={"": 0})
            model = PeftModel.from_pretrained(base, info.model)
        else:
            base = AutoModelForSeq2SeqLM.from_pretrained(info.base_model)
            model = PeftModel.from_pretrained(base, info.model).merge_and_unload().to(dev)
        tok = _tokenizer([info.model, info.base_model])
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(info.model).to(dev)
        tok = _tokenizer([info.model])
    model.eval()
    return model, tok
