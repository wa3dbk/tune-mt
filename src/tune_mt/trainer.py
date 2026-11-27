"""Training loop: LoRA / QLoRA for causal LLMs, full or LoRA fine-tuning for NLLB. Resumable from checkpoints."""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import math
import os
import random
import shutil
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, data as data_mod, languages, profiles
from .config import RESUME_MUTABLE, TrainConfig
from .context import train_context
from .errors import ConfigError, Preempted
from .normalize import Pipeline
from .prompts import build_messages, load_template, render

log = logging.getLogger("tune_mt")


@dataclass
class TrainResult:
    output_dir: Path
    final_dir: Path
    checkpoints: dict = field(default_factory=dict)   # step -> Path
    averaged: Path | None = None
    last_step: int = 0
    preempted: bool = False


class Callback:
    """Subclass and pass to `train(..., callbacks=[...])`. All methods are optional."""

    def on_log(self, step: int, metrics: dict): ...

    def on_save(self, step: int, path: Path): ...

    def on_end(self, result: TrainResult): ...


# --------------------------------------------------------------------------- checkpoints

def _is_resumable(d: Path) -> bool:
    return (d / "trainer_state.json").is_file() and (d / "optimizer.pt").is_file()


def find_resumable(out: Path) -> Path | None:
    cands = [d for d in out.glob("checkpoint-*") if d.is_dir() and not d.name.endswith(".tmp")]
    cands += [out / "last"] if (out / "last").is_dir() else []
    cands += [out]  # a finished run keeps its trainer state in the output dir (extend it with a larger --steps)
    cands = [d for d in cands if _is_resumable(d)]
    if not cands:
        return None
    return max(cands, key=lambda d: (json.loads((d / "trainer_state.json").read_text())["step"], d.name == "last"))


def _has_previous_run(out: Path) -> bool:
    if not out.is_dir():
        return False
    return any(out.glob("checkpoint-*")) or (out / "last").exists() or (out / "trainer_state.json").exists()


def _frozen_config(cfg: TrainConfig) -> dict:
    d = cfg.to_dict()
    eff = d["batch_size"] * d["grad_accum"]
    d = {k: v for k, v in d.items() if k not in RESUME_MUTABLE and k not in ("output_dir", "train", "log_file")}
    d["effective_batch"] = eff
    return json.loads(json.dumps(d, default=str))


def _atomic_dir(final: Path):
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def _commit_dir(tmp: Path, final: Path):
    old = final.with_name(final.name + ".old")
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        os.replace(final, old)
    os.replace(tmp, final)
    if old.exists():
        shutil.rmtree(old)


# --------------------------------------------------------------------------- trainer

class Trainer:
    def __init__(self, cfg: TrainConfig, callbacks=()):
        self.info = profiles.inspect(cfg.model, cfg.profile)
        self.raw_cfg = cfg
        self.callbacks = list(callbacks or [])
        self.preempt = False

    # ---------------------------------------------------------------- setup
    def _prepare(self, resume):
        cfg = self.raw_cfg
        if resume is not None:
            cfg = dataclasses.replace(cfg, resume=resume)
        if self.info.is_adapter:
            # --model points at a LoRA adapter: train on its base model, starting from the adapter's weights
            if cfg.init_from and cfg.init_from != cfg.model:
                raise ConfigError("--model is a LoRA adapter and --init-from is set: pass the base model as "
                                  "--model and the adapter as --init-from")
            log.info("--model is a LoRA adapter: base model %s, initialised from the adapter",
                     self.info.base_model)
            cfg = dataclasses.replace(cfg, init_from=cfg.model)
        if cfg.init_from and (cfg.finetune or self.info.profile.default_finetune) == "lora":
            if not (Path(cfg.init_from) / "adapter_config.json").is_file():
                raise ConfigError(f"--init-from {cfg.init_from}: no adapter_config.json (LoRA expected)")
            from .backends.causal import adapter_rank
            r, a = adapter_rank(cfg.init_from)
            if (r, a) != (cfg.lora_r, cfg.lora_alpha):
                log.info("init adapter %s: using its r=%d alpha=%d", cfg.init_from, r, a)
            cfg = dataclasses.replace(cfg, lora_r=r, lora_alpha=a)
        cfg = cfg.finalize(self.info)
        self.cfg = cfg
        self.arch = self.info.arch
        self.out = Path(cfg.output_dir)
        self.src_label, self.src_code = languages.resolve(cfg.src_lang, self.arch, cfg.src_code)
        self.tgt_label, self.tgt_code = languages.resolve(cfg.tgt_lang, self.arch, cfg.tgt_code)
        if (cfg.src_lang, cfg.tgt_lang) == ("Arabic", "English"):
            log.info("source/target languages left at the defaults (Arabic -> English); "
                     "set --src-lang/--tgt-lang for other pairs")
        self.norm = {"src": Pipeline.parse(cfg.normalize_src), "tgt": Pipeline.parse(cfg.normalize_tgt)}
        self.template = load_template(cfg.prompt) if self.arch == "causal" else None
        self.data = data_mod.load(cfg.train, {"src": cfg.src_col, "tgt": cfg.tgt_col, "group": cfg.group_col,
                                              "train_flag": cfg.train_flag_col, "rejected": cfg.rejected_col},
                                  header=cfg.header)
        self.fingerprint = data_mod.fingerprint(cfg.train)
        if cfg.context_size > 0 and self.data.group is None:
            log.warning("--context-size > 0 without a group column: the previous rows of each file are used "
                        "as context")
        log.info("data: %d rows (%d training targets) from %d file(s); normalisation src=%s tgt=%s",
                 len(self.data), len(self.data.train_rows), self.data.n_files, self.norm["src"].spec,
                 self.norm["tgt"].spec)

        self.resume_from = None
        if cfg.resume:
            self.resume_from = Path(cfg.resume) if isinstance(cfg.resume, str) else find_resumable(self.out)
            if self.resume_from is not None:
                if not _is_resumable(self.resume_from):
                    raise ConfigError(f"{self.resume_from} is not a resumable checkpoint "
                                      f"(no trainer_state.json / optimizer.pt)")
                self._check_resume()
            else:
                log.info("--resume: no resumable checkpoint in %s, starting a new run", self.out)
        if self.resume_from is None and _has_previous_run(self.out) and not cfg.dry_run:
            if not cfg.overwrite:
                raise ConfigError(f"{self.out} already holds a run; use --resume to continue it or --overwrite "
                                  f"to start again")
            for d in list(self.out.glob("checkpoint-*")) + [self.out / "last"]:
                if d.is_dir():
                    shutil.rmtree(d)
        return cfg

    def _check_resume(self):
        st = json.loads((self.resume_from / "trainer_state.json").read_text())
        old, new = st["config"], _frozen_config(self.cfg)
        diffs = [f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(set(old) | set(new))
                 if old.get(k) != new.get(k)]
        if st.get("data_fingerprint") != self.fingerprint:
            diffs.append("training data changed (fingerprint)")
        if diffs and not self.cfg.resume_force:
            raise ConfigError("cannot resume, settings differ from the checkpoint:\n  " + "\n  ".join(diffs) +
                              "\n(use --resume-force to resume anyway)")
        if diffs:
            log.warning("resuming despite differences: %s", "; ".join(diffs))
        if st["step"] >= self.cfg.steps:
            log.warning("checkpoint is at step %d >= --steps %d: nothing to train", st["step"], self.cfg.steps)
        self.resume_state = st

    def _load_model(self):
        cfg = self.cfg
        if self.arch == "causal":
            from .backends import causal
            self.backend = causal.pick_backend(cfg.train_backend, "train", self.info.profile, cfg.quant)
            log.info("loading %s (profile %s, backend %s, quant %s)", self.info.base_model, self.info.profile.name,
                     self.backend, cfg.quant)
            self.model, self.tok = causal.load_for_train(cfg, self.info, self.backend)
            src = self.resume_from or cfg.init_from
            if src:
                causal.load_adapter_weights(self.model, src)
        else:
            from .backends import seq2seq
            self.backend = "hf"
            if cfg.finetune == "full":
                self.model, self.tok = seq2seq.load_for_train(cfg, self.info,
                                                              weights_from=self.resume_from or cfg.init_from)
            else:
                self.model, self.tok = seq2seq.load_for_train(cfg, self.info)
                src = self.resume_from or cfg.init_from
                if src:
                    from .backends.causal import load_adapter_weights
                    load_adapter_weights(self.model, src)
        import torch
        self.device = next(self.model.parameters()).device
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        log.info("trainable parameters: %.1fM", n_train / 1e6)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = cfg.optimizer
        if opt == "adamw8bit":
            try:
                from bitsandbytes.optim import AdamW8bit
                self.optimizer = AdamW8bit(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
            except Exception:
                log.warning("bitsandbytes unavailable: using torch AdamW")
                self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        elif opt == "adamw":
            self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        elif opt == "adafactor":
            from transformers.optimization import Adafactor
            self.optimizer = Adafactor(params, scale_parameter=False, relative_step=False, lr=cfg.lr,
                                       clip_threshold=1.0, weight_decay=cfg.weight_decay)
        else:
            raise ConfigError(f"unknown optimizer {opt!r} (adamw8bit, adamw, adafactor)")
        from transformers import get_constant_schedule_with_warmup
        self.scheduler = get_constant_schedule_with_warmup(self.optimizer, num_warmup_steps=cfg.warmup_steps)

    # ---------------------------------------------------------------- metadata
    def _tune_mt_json(self, step):
        cfg = self.cfg
        d = {
            "tune_mt_version": __version__, "run_id": self.run_id, "step": step, "arch": self.arch,
            "profile": self.info.profile.name,
            "base_model": self.info.base_model if not (self.arch == "seq2seq" and cfg.finetune == "full")
            else (self.base_of_full or self.info.base_model),
            "finetune": cfg.finetune, "quant": cfg.quant,
            "src_lang": cfg.src_lang, "tgt_lang": cfg.tgt_lang, "src_code": self.src_code, "tgt_code": self.tgt_code,
            "direction": cfg.direction,
            "normalize_src": self.norm["src"].spec, "normalize_tgt": self.norm["tgt"].spec,
        }
        if self.arch == "causal":
            d.update(prompt=self.template, context_size=cfg.context_size, context_dynamic=cfg.context_dynamic,
                     context_separator=cfg.context_separator)
        if cfg.finetune == "lora":
            d["lora"] = {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout,
                         "targets": list(cfg.lora_targets)}
        return d

    def _save(self, final: Path, step: int, trainer_state: bool):
        import numpy as np
        import torch
        tmp = _atomic_dir(final)
        self.model.save_pretrained(str(tmp))
        self.tok.save_pretrained(str(tmp))
        acfg_p = tmp / "adapter_config.json"
        if acfg_p.is_file():  # keep the portable base id (not a local cache path, e.g. in offline mode)
            acfg = json.loads(acfg_p.read_text())
            if acfg.get("base_model_name_or_path") != self.info.base_model:
                acfg["base_model_name_or_path"] = self.info.base_model
                acfg_p.write_text(json.dumps(acfg, indent=2))
        (tmp / "tune_mt.json").write_text(json.dumps(self._tune_mt_json(step), indent=2, ensure_ascii=False))
        if trainer_state:
            torch.save(self.optimizer.state_dict(), tmp / "optimizer.pt")
            torch.save(self.scheduler.state_dict(), tmp / "scheduler.pt")
            torch.save({"python": self.rng.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                       tmp / "rng_state.pt")
            (tmp / "trainer_state.json").write_text(json.dumps({
                "step": step, "examples_seen": self.examples_seen, "run_id": self.run_id,
                "config": _frozen_config(self.cfg), "data_fingerprint": self.fingerprint,
                "tune_mt_version": __version__, "loss_tail": self.losses[-100:],
            }, indent=2))
        _commit_dir(tmp, final)
        for cb in self.callbacks:
            if hasattr(cb, "on_save"):
                cb.on_save(step, final)
        return final

    def _restore_state(self):
        import numpy as np
        import torch
        d = self.resume_from
        self.optimizer.load_state_dict(torch.load(d / "optimizer.pt", map_location="cpu", weights_only=False))
        self.scheduler.load_state_dict(torch.load(d / "scheduler.pt", weights_only=False))
        rs = torch.load(d / "rng_state.pt", weights_only=False)
        self.rng.setstate(rs["python"])
        np.random.set_state(rs["numpy"])
        torch.set_rng_state(rs["torch"])
        if rs.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rs["cuda"])
        st = self.resume_state
        self.run_id = st["run_id"]
        self.examples_seen = st["examples_seen"]
        self.losses = list(st.get("loss_tail", []))
        log.info("resumed from %s at step %d", d, st["step"])
        return st["step"]

    # ---------------------------------------------------------------- batches
    def _source(self, idx, col):
        cur = self.norm[col]((self.data.src if col == "src" else self.data.tgt)[idx])
        cfg = self.cfg
        if self.arch != "causal" or cfg.context_size <= 0:
            return [], cur
        k = self.rng.randint(0, cfg.context_size) if cfg.context_dynamic else cfg.context_size
        rows = train_context(idx, k, self.data.run_start)
        texts = self.data.src if col == "src" else self.data.tgt
        return [self.norm[col](texts[j]) for j in rows], cur

    def _tokenize_pair(self, src_text, tgt_text, lang_a, lang_b, ctx):
        msgs = build_messages(src_text, lang_a, lang_b, self.template, context=ctx,
                              separator=self.cfg.context_separator)
        prompt = render(self.tok, msgs, self.info.profile.chat_template_kwargs)
        full = prompt + tgt_text + (self.tok.eos_token or "")
        p_ids = self.tok(prompt, add_special_tokens=False).input_ids
        f_ids = self.tok(full, add_special_tokens=False, truncation=True, max_length=self.cfg.max_length).input_ids
        plen = min(len(p_ids), len(f_ids))
        return f_ids, [-100] * plen + f_ids[plen:]

    def _pad(self, ids_list, labs_list):
        import torch
        L = max(len(x) for x in ids_list)
        pad = self.tok.pad_token_id
        ids = [x + [pad] * (L - len(x)) for x in ids_list]
        labs = [x + [-100] * (L - len(x)) for x in labs_list]
        attn = [[1] * len(x) + [0] * (L - len(x)) for x in ids_list]
        t = lambda v: torch.tensor(v, dtype=torch.long, device=self.device)
        return t(ids), t(attn), t(labs)

    def _directions(self, labels):
        langs = [("src", labels[0]), ("tgt", labels[1])]
        return langs if self.cfg.direction == "src2tgt" else self.rng.sample(langs, 2)

    def _causal_microbatch(self):
        import torch
        cfg = self.cfg
        (col_a, lang_a), (col_b, lang_b) = self._directions((self.src_label, self.tgt_label))
        ids_l, labs_l, rej = [], [], []
        for _ in range(cfg.batch_size):
            idx = self.rng.choice(self.data.train_rows)
            ctx, s = self._source(idx, col_a)
            t = self.norm[col_b]((self.data.src if col_b == "src" else self.data.tgt)[idx])
            ids, labs = self._tokenize_pair(s, t, lang_a, lang_b, ctx)
            ids_l.append(ids)
            labs_l.append(labs)
            if cfg.cpo_weight > 0 and self.data.rejected and self.data.rejected[idx] is not None:
                rids, rlabs = self._tokenize_pair(s, self.norm[col_b](self.data.rejected[idx]), lang_a, lang_b, ctx)
                rej.append((len(ids_l) - 1, rids, rlabs))
        n_pairs = len(rej)
        if n_pairs:
            ids_l += [r[1] for r in rej]
            labs_l += [r[2] for r in rej]
        input_ids, attn, labels = self._pad(ids_l, labs_l)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.info.profile.train_autocast_bf16
                            and self.device.type == "cuda"):
            if not n_pairs:
                return self.model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            out = self.model(input_ids=input_ids, attention_mask=attn)
            tl = labels[:, 1:]
            mask = tl != -100
            sel = out.logits[:, :-1][mask].float()
            tok_lp = torch.log_softmax(sel, -1).gather(-1, tl[mask].unsqueeze(-1)).squeeze(-1)
            lp = torch.zeros(mask.shape, device=self.device, dtype=tok_lp.dtype)
            lp[mask] = tok_lp
            seq_lp, seq_n = lp.sum(-1), mask.sum(-1).clamp(min=1)
            nb = cfg.batch_size
            nll = -(seq_lp[:nb].sum() / seq_n[:nb].sum())
            ci = torch.tensor([r[0] for r in rej], device=self.device)
            avg_c = (seq_lp / seq_n)[ci]
            avg_r = (seq_lp / seq_n)[nb:nb + n_pairs]
            pref = -torch.nn.functional.logsigmoid(cfg.cpo_beta * (avg_c - avg_r)).mean()
            return nll + cfg.cpo_weight * pref

    def _seq2seq_microbatch(self):
        cfg = self.cfg
        (col_a, code_a), (col_b, code_b) = self._directions((self.src_code, self.tgt_code))
        xx, yy = [], []
        for _ in range(cfg.batch_size):
            idx = self.rng.choice(self.data.train_rows)
            xx.append(self.norm[col_a]((self.data.src if col_a == "src" else self.data.tgt)[idx]))
            yy.append(self.norm[col_b]((self.data.src if col_b == "src" else self.data.tgt)[idx]))
        self.tok.src_lang = code_a
        x = self.tok(xx, return_tensors="pt", padding=True, truncation=True, max_length=cfg.max_length).to(self.device)
        self.tok.src_lang = code_b
        y = self.tok(yy, return_tensors="pt", padding=True, truncation=True, max_length=cfg.max_length).to(self.device)
        y.input_ids[y.input_ids == self.tok.pad_token_id] = -100
        return self.model(**x, labels=y.input_ids).loss

    # ---------------------------------------------------------------- dry run
    def _dry_run(self):
        import statistics
        cfg = self.cfg
        n = min(len(self.data.train_rows), 2000)
        sample = self.rng.sample(self.data.train_rows, n)
        sl = [len(self.data.src[i].split()) for i in sample]
        tl = [len(self.data.tgt[i].split()) for i in sample]
        print(f"rows: {len(self.data)}  training targets: {len(self.data.train_rows)}  files: {self.data.n_files}")
        if self.data.group is not None:
            print(f"groups (contiguous runs): {len(set(self.data.run_start))}")
        print(f"words per segment (sample of {n}): src mean {statistics.mean(sl):.1f} max {max(sl)}; "
              f"tgt mean {statistics.mean(tl):.1f} max {max(tl)}")
        print(f"examples per step: {cfg.batch_size * cfg.grad_accum}; total examples: "
              f"{cfg.steps * cfg.batch_size * cfg.grad_accum} "
              f"({cfg.steps * cfg.batch_size * cfg.grad_accum / len(self.data.train_rows):.2f} passes)")
        for k in range(min(3, len(self.data.train_rows))):
            idx = self.data.train_rows[k]
            ctx, s = self._source(idx, "src")
            t = self.norm["tgt"](self.data.tgt[idx])
            if self.arch == "causal":
                msgs = build_messages(s, self.src_label, self.tgt_label, self.template, context=ctx,
                                      separator=cfg.context_separator)
                print(f"--- example {k + 1} (messages; the chat template is applied at training time)")
                for m in msgs:
                    print(f"[{m['role']}]\n{m['content']}")
                print(f"[assistant / target]\n{t}")
            else:
                print(f"--- example {k + 1}\n[{self.src_code}] {s}\n[{self.tgt_code}] {t}")

    # ---------------------------------------------------------------- main loop
    def run(self, resume=None) -> TrainResult:
        import numpy as np
        cfg = self._prepare(resume)
        self.rng = random.Random(cfg.seed)
        np.random.seed(cfg.seed)
        if cfg.dry_run:
            self._dry_run()
            return TrainResult(output_dir=self.out, final_dir=self.out)
        import torch
        torch.manual_seed(cfg.seed)
        self.out.mkdir(parents=True, exist_ok=True)
        self.base_of_full = None
        if self.arch == "seq2seq" and cfg.finetune == "full":
            prev = self.info.tune_mt or {}
            self.base_of_full = prev.get("base_model") or self.info.base_model
        self._load_model()
        self.run_id = uuid.uuid4().hex[:12]
        self.examples_seen = 0
        self.losses = []
        start = self._restore_state() if self.resume_from is not None else 0
        import yaml
        (self.out / "train_config.yaml").write_text(yaml.safe_dump(
            {k: v for k, v in cfg.to_dict().items() if k != "progress"}, sort_keys=False, allow_unicode=True))

        old_handlers = {}

        def _on_signal(signum, frame):
            log.warning("received signal %d: saving last/ after this step", signum)
            self.preempt = True
        for s in (signal.SIGTERM, signal.SIGUSR1):
            try:
                old_handlers[s] = signal.signal(s, _on_signal)
            except ValueError:  # not in the main thread
                pass

        result = TrainResult(output_dir=self.out, final_dir=self.out)
        for s in cfg.save_steps:
            if (self.out / f"checkpoint-{s}").is_dir() and s <= start:
                result.checkpoints[s] = self.out / f"checkpoint-{s}"
        micro = self._causal_microbatch if self.arch == "causal" else self._seq2seq_microbatch
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.model.train()
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        log_f = open(cfg.log_file, "a", encoding="utf-8")
        t0, ex0 = time.time(), self.examples_seen
        bar = None
        if cfg.progress:
            from tqdm.auto import tqdm
            bar = tqdm(total=cfg.steps, initial=start, desc="train")
        step = start
        try:
            for step in range(start + 1, cfg.steps + 1):
                self.optimizer.zero_grad(set_to_none=True)
                step_losses = []
                for _ in range(cfg.grad_accum):
                    try:
                        loss = micro()
                        (loss / cfg.grad_accum).backward()
                        step_losses.append(loss.item())
                    except RuntimeError as e:  # includes CUDA OOM: skip this update
                        self.optimizer.zero_grad(set_to_none=True)
                        loss = None
                        gc.collect()
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        log.warning("step %d: %s; update skipped", step, str(e).splitlines()[0][:200])
                        step_losses = []
                        break
                self.examples_seen += cfg.batch_size * cfg.grad_accum
                if step_losses:
                    m = float(np.mean(step_losses))
                    if not math.isfinite(m):
                        log.warning("step %d: non-finite loss; update skipped", step)
                        self.optimizer.zero_grad(set_to_none=True)
                    else:
                        if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                        self.optimizer.step()
                        self.scheduler.step()
                        self.losses.append(m)
                if bar:
                    bar.update(1)
                if step % cfg.log_every == 0 and self.losses:
                    dt = max(time.time() - t0, 1e-9)
                    metrics = {"step": step, "loss": float(np.mean(self.losses[-cfg.log_every:])),
                               "lr": self.scheduler.get_last_lr()[0],
                               "examples_per_s": (self.examples_seen - ex0) / dt,
                               "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available()
                               else 0.0}
                    log.info("step %d  loss %.4f  lr %.2e  %.1f ex/s", step, metrics["loss"], metrics["lr"],
                             metrics["examples_per_s"])
                    log_f.write(json.dumps(metrics) + "\n")
                    log_f.flush()
                    for cb in self.callbacks:
                        if hasattr(cb, "on_log"):
                            cb.on_log(step, metrics)
                if step in cfg.save_steps:
                    p = self._save(self.out / f"checkpoint-{step}", step, cfg.save_trainer_state == "all")
                    result.checkpoints[step] = p
                    log.info("snapshot saved: %s", p)
                if self.preempt or (cfg.checkpoint_every and step % cfg.checkpoint_every == 0
                                    and step < cfg.steps):
                    self._save(self.out / "last", step, True)
                    if self.preempt:
                        raise Preempted(f"stopped at step {step}; resume with --resume")
            # final model in the output dir root (no trainer state needed: last/ or snapshots hold it)
            tmpfinal = self.out / "final"
            self._save(tmpfinal, step, True)
            for f in tmpfinal.iterdir():
                dst = self.out / f.name
                if dst.is_dir():
                    shutil.rmtree(dst)
                os.replace(f, dst)
            tmpfinal.rmdir()
            if (self.out / "last").is_dir():
                shutil.rmtree(self.out / "last")
            result.last_step = step
            log.info("saved final model to %s (step %d)", self.out, step)
        except Preempted:
            result.preempted = True
            result.last_step = step
            raise
        finally:
            log_f.close()
            if bar:
                bar.close()
            for s, h in old_handlers.items():
                signal.signal(s, h)
        if cfg.average_saves:
            from .average import average_checkpoints
            name = "avg-" + "-".join(str(s) for s in cfg.average_saves)
            result.averaged = average_checkpoints([self.out / f"checkpoint-{s}" for s in cfg.average_saves],
                                                  out=self.out / name)
            log.info("averaged %s -> %s", cfg.average_saves, result.averaged)
        for cb in self.callbacks:
            if hasattr(cb, "on_end"):
                cb.on_end(result)
        return result


def train(cfg: TrainConfig, resume=None, callbacks=()) -> TrainResult:
    """Train according to `cfg`. `resume=True` continues from the newest resumable checkpoint in the output
    directory (or starts fresh if none), `resume="path"` from a given checkpoint."""
    return Trainer(cfg, callbacks).run(resume=resume)
