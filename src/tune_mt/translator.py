"""Inference: `Translator` keeps a model loaded and translates lists of lines or files."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

from . import data as data_mod, languages, profiles
from .config import DEFAULT_SRC_LANG, DEFAULT_TGT_LANG, InferConfig
from .context import infer_context
from .errors import ConfigError, OutputExistsError
from .normalize import Pipeline
from .prompts import build_messages, flatten_generation, load_template, render

log = logging.getLogger("tune_mt")


def parse_max_new_tokens(v, arch):
    if v is None:
        v = 256 if arch == "causal" else "32+3x"
    if isinstance(v, int) or str(v).isdigit():
        return int(v), 0.0
    m = re.fullmatch(r"\s*(\d+)\s*\+\s*([\d.]+)\s*x\s*", str(v))
    if not m:
        raise ConfigError(f"--max-new-tokens must be an int or 'A+Bx' (got {v!r})")
    return int(m.group(1)), float(m.group(2))


class Translator:
    """Load once, translate many times.

        with Translator.load("runs/x/checkpoint-500", context_size=20) as tr:
            out = tr.translate(lines, groups=groups)
    """

    def __init__(self, cfg: InferConfig):
        self.cfg = cfg
        self.info = profiles.inspect(cfg.model, cfg.profile)
        self.arch = self.info.arch
        self.warnings: list[str] = []
        tm = self.info.tune_mt or {}

        def pick(name, default, tm_key=None):
            v = getattr(cfg, name)
            t = tm.get(tm_key or name)
            if v is not None and t is not None and v != t:
                self._warn(f"--{name.replace('_', '-')} {v!r} differs from training ({t!r})")
            return v if v is not None else (t if t is not None else default)

        src_lang = pick("src_lang", DEFAULT_SRC_LANG)
        tgt_lang = pick("tgt_lang", DEFAULT_TGT_LANG)
        self.src_label, self.src_code = languages.resolve(src_lang, self.arch, cfg.src_code or tm.get("src_code"))
        self.tgt_label, self.tgt_code = languages.resolve(tgt_lang, self.arch, cfg.tgt_code or tm.get("tgt_code"))
        norm_spec = pick("normalize", "default", "normalize_src")
        self.norm = Pipeline.parse(norm_spec)
        prof = self.info.profile
        if self.arch == "causal":
            self.template = load_template(cfg.prompt if cfg.prompt is not None else tm.get("prompt", "default"))
            self.separator = cfg.context_separator if cfg.context_separator is not None else \
                tm.get("context_separator", "\n")
        else:
            if cfg.context_size > 0:
                raise ConfigError("--context-size is only supported for causal LLMs")
            if cfg.prompt is not None:
                raise ConfigError("--prompt is only used by causal LLMs")
        self.decoding = cfg.decoding if cfg.decoding != "auto" else prof.default_decoding
        if self.decoding not in ("greedy", "beam", "sample"):
            raise ConfigError("--decoding must be auto, greedy, beam or sample")
        if cfg.num_samples > 1 and self.decoding != "sample":
            raise ConfigError("--num-samples > 1 requires --decoding sample")
        self.num_samples = cfg.num_samples if self.decoding == "sample" else 1
        self.quant = cfg.quant or tm.get("quant") or ("4bit" if self.arch == "causal" else "none")
        self.max_new = parse_max_new_tokens(cfg.max_new_tokens, self.arch)
        K = cfg.context_size
        if cfg.max_input_length == "auto":
            self.max_input = (1024 if K <= 10 else 2048 if K <= 20 else 3072) if self.arch == "causal" else 1024
        else:
            self.max_input = int(cfg.max_input_length)
        if cfg.batch_size == "auto":
            if self.arch == "causal":
                bs = 16 if K <= 10 else 12 if K <= 20 else 8
                p = self.info.approx_params()
                bs = max(1, bs // 3) if p > 20e9 else max(1, bs * 2 // 3) if p > 10e9 else bs
                if self.num_samples > 2:
                    bs = max(1, bs * 2 // self.num_samples)
            else:
                bs = 10
        else:
            bs = int(cfg.batch_size)
        self.batch_size = bs
        self._load()

    def _warn(self, msg):
        log.warning(msg)
        self.warnings.append(msg)

    @classmethod
    def load(cls, model, **overrides) -> "Translator":
        return cls(InferConfig(model=str(model), **overrides))

    def _load(self):
        import torch
        torch.manual_seed(self.cfg.seed)
        if self.arch == "causal":
            from .backends import causal
            self.backend = causal.pick_backend(self.cfg.backend, "infer", self.info.profile, self.quant,
                                               beam=self.decoding == "beam")
            log.info("loading %s (profile %s, backend %s, quant %s)", self.info.model, self.info.profile.name,
                     self.backend, self.quant)
            self.model, self.tok = causal.load_for_infer(self.info, self.backend, self.quant,
                                                         self.max_input + self.max_new[0])
        else:
            from .backends import seq2seq
            if self.cfg.backend not in ("auto", "hf"):
                raise ConfigError("NLLB only has the hf backend")
            self.backend = "hf"
            self.model, self.tok = seq2seq.load_for_infer(self.info, self.quant)
        self.device = next(self.model.parameters()).device

    def close(self):
        import torch
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def settings(self) -> dict:
        return {"model": self.info.model, "base_model": self.info.base_model, "profile": self.info.profile.name,
                "arch": self.arch, "backend": self.backend, "quant": self.quant,
                "src_lang": self.src_label, "tgt_lang": self.tgt_label, "src_code": self.src_code,
                "tgt_code": self.tgt_code, "normalize": self.norm.spec, "context_size": self.cfg.context_size,
                "decoding": self.decoding, "num_beams": self.cfg.num_beams if self.decoding == "beam" else 1,
                "num_samples": self.num_samples, "batch_size": self.batch_size, "max_input_length": self.max_input,
                "max_new_tokens": self.max_new, "prompt": getattr(self, "template", None)}

    # ------------------------------------------------------------------ generation
    def _gen_kwargs(self):
        if self.decoding == "sample":
            return dict(do_sample=True, num_return_sequences=self.num_samples, temperature=self.cfg.temperature,
                        top_p=1.0, top_k=0, epsilon_cutoff=self.cfg.epsilon)
        return dict(do_sample=False, num_beams=self.cfg.num_beams if self.decoding == "beam" else 1)

    def _generate(self, items):
        """items: list of (context, source). Returns a flat list (num_samples outputs per item, contiguous).
        On CUDA OOM the batch is split in halves and retried, outside the except block so that the failed
        attempt's tensors are freed first; a single item that still fails gets empty output(s)."""
        import torch
        oom = False
        try:
            out = self._generate_once(items)
        except torch.OutOfMemoryError:
            oom = True
        if not oom:
            return out
        gc.collect()
        torch.cuda.empty_cache()
        if len(items) == 1:
            self._warn("OOM on a single segment; writing an empty output")
            return [""] * self.num_samples
        h = len(items) // 2
        log.info("OOM on a batch of %d; retrying as %d + %d", len(items), h, len(items) - h)
        return self._generate(items[:h]) + self._generate(items[h:])

    def _generate_once(self, items):
        import torch
        a, b = self.max_new
        if self.arch == "causal":
            prompts = [render(self.tok, build_messages(src, self.src_label, self.tgt_label, self.template,
                                                       context=ctx, separator=self.separator),
                              self.info.profile.chat_template_kwargs) for ctx, src in items]
            inputs = self.tok(prompts, return_tensors="pt", padding=True, truncation=True,
                              max_length=self.max_input).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=int(a + b * inputs.input_ids.shape[1]),
                                          pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
                                          **self._gen_kwargs())
            gen = out[:, inputs.input_ids.shape[1]:]
            res = [flatten_generation(t) for t in self.tok.batch_decode(gen, skip_special_tokens=True)]
        else:
            self.tok.src_lang = self.src_code
            inputs = self.tok([src for _, src in items], return_tensors="pt", padding=True, truncation=True,
                              max_length=self.max_input).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**inputs, forced_bos_token_id=self.tok.convert_tokens_to_ids(self.tgt_code),
                                          max_new_tokens=int(a + b * inputs.input_ids.shape[1]),
                                          **self._gen_kwargs())
            res = [t.replace("\n", " ") for t in self.tok.batch_decode(out, skip_special_tokens=True)]
        del inputs, out
        return res

    # ------------------------------------------------------------------ public API
    def _run(self, lines, groups=None, need=None, partial=None, progress=None):
        n = len(lines)
        if groups is not None and len(groups) != n:
            raise ConfigError(f"{len(groups)} group ids for {n} lines")
        if need is not None and len(need) != n:
            raise ConfigError(f"{len(need)} need flags for {n} lines")
        norm = [self.norm(l) if l.strip() else "" for l in lines]
        todo = [i for i in range(n) if norm[i].strip() and (need is None or need[i])]
        K = self.cfg.context_size if self.arch == "causal" else 0
        done: list = []
        pf = None
        if partial:
            if os.path.exists(partial):
                done = open(partial, encoding="utf-8").read().split("\n")[:-1]
                log.info("resuming from %s: %d of %d segments already done", partial, len(done), len(todo))
            pf = open(partial, "a", encoding="utf-8")
        show = self.cfg.progress if progress is None else progress
        rng = range(len(done), len(todo), self.batch_size)
        if show:
            from tqdm.auto import tqdm
            rng = tqdm(rng, desc="translate", total=(len(todo) - len(done) + self.batch_size - 1) // self.batch_size)
        res = list(done)
        for s in rng:
            idx = todo[s:s + self.batch_size]
            items = [(infer_context(i, norm, groups, K), norm[i]) for i in idx]
            dec = self._generate(items)
            if self.num_samples > 1:
                res += [dec[j:j + self.num_samples] for j in range(0, len(dec), self.num_samples)]
            else:
                res += dec
                if pf:
                    pf.write("".join(d.replace("\n", " ") + "\n" for d in dec))
                    pf.flush()
        if pf:
            pf.close()
        empty = [""] * self.num_samples if self.num_samples > 1 else ""
        full = [empty] * n
        for i, t in zip(todo, res):
            full[i] = t
        return full

    def translate(self, lines, groups=None, need=None, partial=None, progress=None) -> list[str]:
        """Translate `lines` (one segment each; blank lines give blank outputs). `groups`: one conversation id per
        line (context never crosses groups). `need`: booleans; False lines are not translated (empty output)
        but still serve as context. `partial`: a file to append finished lines to and resume from."""
        if self.num_samples > 1:
            raise ConfigError("this Translator samples; use .sample()")
        return self._run(lines, groups, need, partial, progress)

    def sample(self, lines, n=8, groups=None, need=None, progress=None) -> list[list[str]]:
        """n sampled translations per line (epsilon sampling, see --epsilon / --temperature).
        Returns one list of n strings per line; the Translator's own decoding settings are left unchanged."""
        if n < 2:
            raise ConfigError("sample() needs n >= 2")
        saved = self.decoding, self.num_samples
        self.decoding, self.num_samples = "sample", n
        try:
            return self._run(lines, groups, need, None, progress)
        finally:
            self.decoding, self.num_samples = saved

    def translate_file(self, input, output, input_format="text", src_col=0, header=False, group_file=None,
                       group_col=None, need_file=None, need_col=None, if_exists="error", refs=(),
                       metrics="bleu,chrf++") -> dict:
        """Translate a file; writes `output` (and output.s<k> when sampling, output.log, output.scores.json)."""
        if output != "-" and Path(output).exists():
            if if_exists == "skip":
                log.info("%s exists: skipped", output)
                return {"skipped": True}
            if if_exists == "error":
                raise OutputExistsError(f"{output} exists (use --if-exists skip|overwrite)")
        if input_format == "tsv":
            lines = data_mod.read_column(input, src_col, header)
            groups = data_mod.read_column(input, group_col, header) if group_col is not None else None
            need = [v.strip() == "1" for v in data_mod.read_column(input, need_col, header)] \
                if need_col is not None else None
        else:
            lines = data_mod.read_lines(input)
            groups = need = None
        if group_file:
            groups = data_mod.read_lines(group_file)
        if need_file:
            need = [v.strip() == "1" for v in data_mod.read_lines(need_file)]
        log.info("translating %d lines from %s", len(lines), input)
        t0 = time.time()
        partial = output + ".partial" if output != "-" and self.num_samples == 1 else None
        out = self._run(lines, groups, need, partial)
        if self.num_samples > 1:
            for k in range(self.num_samples):
                with open(f"{output}.s{k}", "w", encoding="utf-8") as f:
                    f.writelines(c[k] + "\n" for c in out)
            out = [c[0] for c in out]
        f = sys.stdout if output == "-" else open(output + ".tmp", "w", encoding="utf-8")
        f.writelines(t + "\n" for t in out)
        if f is not sys.stdout:
            f.close()
            os.replace(output + ".tmp", output)
            if partial and os.path.exists(partial):
                os.remove(partial)
        info = {"input": input, "output": output, "lines": len(lines), "seconds": round(time.time() - t0, 1),
                **self.settings(), "warnings": self.warnings}
        scores = None
        if refs:
            from .scoring import score
            scores = score({"hyp": out}, [data_mod.read_lines(r) for r in refs], metrics=metrics)["systems"]["hyp"]
            info["scores"] = scores
            print(json.dumps(scores, ensure_ascii=False))
        if output != "-":
            Path(output + ".log").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
            if scores is not None:
                Path(output + ".scores.json").write_text(json.dumps(scores, indent=2))
        log.info("wrote %s", output)
        return info
