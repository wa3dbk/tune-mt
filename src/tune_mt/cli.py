"""tune-mt command line: train, infer, average, score, mbr, mbr-select.

Every option of `train` / `infer` can also be given in a YAML file (--config); command-line flags win.
Exit codes: 0 ok, 1 runtime error, 2 bad options, 3 output exists, 4 model/option incompatibility,
75 training pre-empted (resubmit with --resume).
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .errors import ConfigError, TuneMTError

S = argparse.SUPPRESS
log = logging.getLogger("tune_mt")


def _add(g, *names, **kw):
    kw.setdefault("default", S)
    g.add_argument(*names, **kw)


# ----------------------------------------------------------------------------- train
def _train_parser(sub):
    p = sub.add_parser("train", help="fine-tune an LLM (LoRA/QLoRA) or NLLB (full or LoRA)",
                       formatter_class=argparse.RawDescriptionHelpFormatter, description=TRAIN_EPILOG)
    g = p.add_argument_group("model and data")
    _add(g, "--config", action="append", metavar="FILE",
         help="YAML config (repeatable, later files win); 'recipe:NAME' loads a shipped recipe")
    _add(g, "--model", help="HF model id or local dir (decides the architecture and profile)")
    _add(g, "--train", action="append", metavar="FILE[*N]", help="training TSV, optionally up-sampled N times "
         "(repeatable)")
    _add(g, "--output-dir", help="where checkpoints and the final model go")
    _add(g, "--header", action="store_true", help="TSV files have a header row; columns may be names")
    _add(g, "--src-col", help="source column (index or name, default 0)")
    _add(g, "--tgt-col", help="target column (default 1)")
    _add(g, "--group-col", help="conversation/document id column (context never crosses groups)")
    _add(g, "--train-flag-col", help="column with 1 = training target, other = context-only row")
    _add(g, "--rejected-col", help="column with a rejected translation (preference loss, causal only)")
    _add(g, "--profile", help="force a model profile (see --show-profile)")
    g = p.add_argument_group("languages and text")
    _add(g, "--src-lang", help="source language: a name (LLM prompt) or FLORES-200 code. Default: Arabic")
    _add(g, "--tgt-lang", help="target language. Default: English")
    _add(g, "--src-code", help="NLLB: explicit FLORES-200 code when --src-lang is a custom name")
    _add(g, "--tgt-code", help="NLLB: explicit FLORES-200 code for the target")
    _add(g, "--direction", choices=["src2tgt", "both"], help="src2tgt (default) or both directions")
    _add(g, "--normalize", help="normalisation pipeline for both sides (default: 'default'; 'none' disables)")
    _add(g, "--normalize-src", help="pipeline for the source side only")
    _add(g, "--normalize-tgt", help="pipeline for the target side only")
    _add(g, "--seed", type=int, help="random seed (default 1)")
    g = p.add_argument_group("fine-tuning mode")
    _add(g, "--finetune", choices=["lora", "full"], help="lora (LLM default) or full (NLLB default)")
    _add(g, "--quant", choices=["4bit", "8bit", "none"], help="base weights quantisation (LoRA only)")
    _add(g, "--lora-r", type=int, help="LoRA rank (default 16)")
    _add(g, "--lora-alpha", type=int, help="LoRA alpha (default 16)")
    _add(g, "--lora-dropout", type=float, help="LoRA dropout (default 0)")
    _add(g, "--lora-targets", help="comma-separated module names (default: from profile)")
    _add(g, "--train-backend", choices=["auto", "unsloth", "hf"], help="LLM training backend (default auto)")
    _add(g, "--init-from", metavar="DIR", help="start a NEW run from these weights (LoRA adapter or NLLB "
         "checkpoint), e.g. stage 2")
    g = p.add_argument_group("prompt and context (LLMs)")
    _add(g, "--prompt", help="prompt template: 'default' or a YAML file (system/user/user_with_context)")
    _add(g, "--context-size", type=int, help="K previous source sentences of the same group as context")
    _add(g, "--context-dynamic", action="store_true", help="sample k in 0..K per example")
    _add(g, "--context-separator", help="separator between context sentences (default newline)")
    g = p.add_argument_group("optimisation")
    _add(g, "--steps", type=int, help="optimiser updates (examples drawn with replacement)")
    _add(g, "--batch-size", type=int, help="micro-batch size")
    _add(g, "--grad-accum", type=int, help="gradient accumulation (effective batch = batch-size x grad-accum)")
    _add(g, "--lr", type=float, help="learning rate (constant after warm-up)")
    _add(g, "--warmup-steps", type=int)
    _add(g, "--max-length", type=int, help="LLM: max prompt+target tokens; NLLB: max tokens per side")
    _add(g, "--max-grad-norm", type=float, help="gradient clipping (0 disables)")
    _add(g, "--optimizer", choices=["adamw8bit", "adamw", "adafactor"])
    _add(g, "--weight-decay", type=float)
    _add(g, "--cpo-weight", type=float, help="weight of the CPO preference loss (0 = off)")
    _add(g, "--cpo-beta", type=float)
    g = p.add_argument_group("checkpoints, resuming, logging")
    _add(g, "--save-steps", help="comma-separated steps to keep as checkpoint-<step>/")
    _add(g, "--checkpoint-every", type=int, help="rolling resumable checkpoint last/ every N steps (default 250)")
    _add(g, "--save-trainer-state", choices=["all", "last"],
         help="all: every snapshot is resumable; last: only last/ keeps optimiser state")
    _add(g, "--resume", nargs="?", const=True, metavar="PATH",
         help="continue from the newest resumable checkpoint (or PATH); starts fresh if there is none")
    _add(g, "--resume-force", action="store_true", help="resume even if settings changed")
    _add(g, "--overwrite", action="store_true", help="start again in an output dir that holds a run")
    _add(g, "--average-saves", help="after training, average these saved steps into avg-<steps>/")
    _add(g, "--log-every", type=int)
    _add(g, "--log-file", help="JSON-lines log (default OUTPUT_DIR/train_log.jsonl)")
    _add(g, "--no-progress", dest="progress", action="store_false", help="no progress bar")
    g = p.add_argument_group("inspection (exit without training)")
    g.add_argument("--dry-run", action="store_true", default=S, help="read data, show examples and statistics")
    g.add_argument("--print-config", action="store_true", help="print the resolved config as YAML")
    g.add_argument("--show-prompt", action="store_true", help="print a rendered training prompt")
    g.add_argument("--show-profile", action="store_true", help="print the resolved model profile")
    g.add_argument("--list-recipes", action="store_true", help="list shipped recipes")
    p.set_defaults(func=cmd_train)


def _collect(args, drop) -> dict:
    return {k: v for k, v in vars(args).items() if k not in drop}


def _train_config(args):
    from .config import TrainConfig, load_yaml
    d = {}
    for c in getattr(args, "config", []) or []:
        d.update(load_yaml(c))
    cli = _collect(args, {"config", "func", "cmd", "print_config", "show_prompt", "show_profile", "list_recipes",
                          "quiet", "verbose"})
    if "train" in cli and "train" in d:
        log.info("--train on the command line replaces the config file's train list")
    d.update(cli)
    return TrainConfig.from_dict(d)


def cmd_train(args):
    from . import profiles
    from .config import list_recipes
    if args.list_recipes:
        for r in list_recipes():
            p = Path(__file__).parent / "recipes" / f"{r}.yaml"
            first = next((l[1:].strip() for l in p.read_text().splitlines() if l.startswith("#")), "")
            print(f"{r:18s} {first}")
        return 0
    cfg = _train_config(args)
    if not cfg.model:
        raise ConfigError("--model is required")
    info = profiles.inspect(cfg.model, cfg.profile)
    if args.show_profile:
        print(json.dumps({"model": info.model, "base_model": info.base_model, "model_type": info.model_type,
                          "is_adapter": info.is_adapter, "profile": info.profile.to_dict()}, indent=2))
        return 0
    if args.print_config:
        import yaml
        print(yaml.safe_dump(cfg.finalize(info).to_dict(), sort_keys=False, allow_unicode=True))
        return 0
    if args.show_prompt:
        return _show_prompt(cfg, info)
    from .trainer import train
    res = train(cfg)
    if not cfg.dry_run:
        print(json.dumps({"final": str(res.final_dir), "checkpoints": {k: str(v) for k, v in res.checkpoints.items()},
                          "averaged": str(res.averaged) if res.averaged else None, "last_step": res.last_step}))
    return 0


def _show_prompt(cfg, info):
    from . import languages
    from .context import train_context
    from .data import load
    from .normalize import Pipeline
    from .prompts import build_messages, load_template
    if info.arch != "causal":
        raise ConfigError("--show-prompt is for causal LLMs (NLLB has no prompt)")
    c = cfg.finalize(info)
    ds = load(c.train, {"src": c.src_col, "tgt": c.tgt_col, "group": c.group_col, "train_flag": c.train_flag_col,
                        "rejected": c.rejected_col}, header=c.header)
    ns, nt = Pipeline.parse(c.normalize_src), Pipeline.parse(c.normalize_tgt)
    idx = next((i for i in ds.train_rows if i - ds.run_start[i] >= c.context_size), ds.train_rows[0])
    ctx = [ns(ds.src[j]) for j in train_context(idx, c.context_size, ds.run_start)]
    sl, _ = languages.resolve(c.src_lang, "causal", c.src_code)
    tl, _ = languages.resolve(c.tgt_lang, "causal", c.tgt_code)
    msgs = build_messages(ns(ds.src[idx]), sl, tl, load_template(c.prompt), context=ctx,
                          separator=c.context_separator)
    tgt = nt(ds.tgt[idx])
    try:
        from transformers import AutoTokenizer
        from .backends.causal import _unwrap
        from .prompts import ensure_chat_template, render
        tok = _unwrap(AutoTokenizer.from_pretrained(info.base_model), info.profile)
        ensure_chat_template(tok, info.profile.chat_template_fallback)
        print(render(tok, msgs, info.profile.chat_template_kwargs) + ">>>" + tgt + (tok.eos_token or "") + "<<<")
        print("\n(the text between >>> and <<< is the training target; everything before it is masked)")
    except Exception as e:  # no tokenizer available: show the messages
        log.info("tokenizer not loadable (%s): showing the chat messages", e)
        for m in msgs:
            print(f"[{m['role']}]\n{m['content']}\n")
        print(f"[assistant = target]\n{tgt}")
    return 0


TRAIN_EPILOG = """Fine-tune a translation model.

  tune-mt train --model unsloth/gemma-3-12b-it-unsloth-bnb-4bit \\
      --train data/train.tsv --src-lang "Iraqi Arabic" --tgt-lang English \\
      --group-col 2 --context-size 10 --context-dynamic \\
      --steps 1000 --save-steps 250,500,1000 --output-dir runs/gemma12b --resume

  tune-mt train --model facebook/nllb-200-distilled-600M --finetune lora \\
      --train data/train.tsv --src-lang acm_Arab --tgt-lang eng_Latn --output-dir runs/nllb-lora
"""


# ----------------------------------------------------------------------------- infer
def _infer_parser(sub):
    p = sub.add_parser("infer", help="translate a file", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description=INFER_EPILOG)
    g = p.add_argument_group("input / output")
    _add(g, "--config", action="append", metavar="FILE", help="YAML config with infer options")
    _add(g, "--model", help="base model, LoRA dir, merged model or NLLB checkpoint")
    _add(g, "--input", help="text file (one segment per line), TSV with --input-format tsv, or -")
    _add(g, "--output", help="output file or -")
    _add(g, "--input-format", choices=["text", "tsv"])
    _add(g, "--header", action="store_true")
    _add(g, "--src-col", help="TSV source column")
    _add(g, "--group-col", help="TSV column with conversation ids")
    _add(g, "--need-col", help="TSV column with 1 = translate this line")
    _add(g, "--group-file", help="one conversation id per input line")
    _add(g, "--need-file", help="one 1/0 per input line; 0-lines get empty output but serve as context")
    _add(g, "--if-exists", choices=["error", "skip", "overwrite"])
    _add(g, "--profile")
    g = p.add_argument_group("languages, prompt, text (default: from the checkpoint's tune_mt.json)")
    _add(g, "--src-lang")
    _add(g, "--tgt-lang")
    _add(g, "--src-code")
    _add(g, "--tgt-code")
    _add(g, "--prompt")
    _add(g, "--normalize", help="normalisation pipeline; 'none' disables it")
    _add(g, "--context-size", type=int, help="K previous lines of the same group as context (LLMs)")
    _add(g, "--context-separator")
    g = p.add_argument_group("decoding")
    _add(g, "--decoding", choices=["auto", "greedy", "beam", "sample"],
         help="auto = greedy for LLMs, beam for NLLB")
    _add(g, "--num-beams", type=int)
    _add(g, "--num-samples", type=int, help="with --decoding sample: N outputs per line -> OUTPUT.s0..")
    _add(g, "--epsilon", type=float)
    _add(g, "--temperature", type=float)
    _add(g, "--max-new-tokens", help="int, or A+Bx (A + B x input tokens)")
    _add(g, "--max-input-length", help="tokens, or auto")
    _add(g, "--batch-size", help="int or auto (OOM halves it)")
    _add(g, "--backend", choices=["auto", "unsloth", "hf"])
    _add(g, "--quant", choices=["4bit", "8bit", "none"])
    _add(g, "--seed", type=int)
    _add(g, "--no-progress", dest="progress", action="store_false")
    g = p.add_argument_group("scoring")
    _add(g, "--ref", action="append", metavar="FILE", help="reference file (repeatable)")
    _add(g, "--metrics", help="comma list of bleu, chrf, chrf++, ter")
    g = p.add_argument_group("inspection")
    g.add_argument("--list-languages", nargs="?", const="", metavar="QUERY", help="list names and FLORES codes")
    g.add_argument("--show-normalization", nargs="?", const=10, type=int, metavar="N",
                   help="show the first N input lines that normalisation changes, then exit")
    g.add_argument("--show-profile", action="store_true")
    p.set_defaults(func=cmd_infer)


INFER_EPILOG = """Translate a file.

  tune-mt infer --model runs/gemma12b/checkpoint-500 --input dev.ar --output dev.en \\
      --src-lang "Iraqi Arabic" --tgt-lang English --context-size 20 --group-file dev.groups --ref dev.ref

  tune-mt infer --model facebook/nllb-200-distilled-600M --src-lang arb_Arab --tgt-lang eng_Latn \\
      --input dev.ar --output dev.nllb.en --normalize none
"""

def cmd_infer(args):
    from . import languages, profiles
    from .config import InferConfig, load_yaml
    if args.list_languages is not None:
        for code, name in languages.table(args.list_languages or None):
            print(f"{code}\t{name}")
        return 0
    d = {}
    for c in getattr(args, "config", []) or []:
        d.update(load_yaml(c))
    d.update(_collect(args, {"config", "func", "cmd", "list_languages", "show_normalization", "show_profile",
                             "quiet", "verbose"}))
    if not d.get("model"):
        raise ConfigError("--model is required")
    if args.show_profile:
        info = profiles.inspect(d["model"], d.get("profile"))
        print(json.dumps({"model": info.model, "base_model": info.base_model, "model_type": info.model_type,
                          "is_adapter": info.is_adapter, "profile": info.profile.to_dict(),
                          "tune_mt": info.tune_mt}, indent=2, ensure_ascii=False))
        return 0
    if args.show_normalization is not None:
        return _show_normalization(d, args.show_normalization)
    for k in ("input", "output"):
        if not d.get(k):
            raise ConfigError(f"--{k} is required")
    cfg = InferConfig.from_dict(d)
    from .translator import Translator
    tr = Translator(cfg)
    tr.translate_file(cfg.input, cfg.output, input_format=cfg.input_format, src_col=cfg.src_col, header=cfg.header,
                      group_file=cfg.group_file, group_col=cfg.group_col, need_file=cfg.need_file,
                      need_col=cfg.need_col, if_exists=cfg.if_exists, refs=cfg.ref, metrics=cfg.metrics)
    return 0


def _show_normalization(d, n):
    from . import profiles
    from .data import read_column, read_lines
    from .normalize import Pipeline
    tm = profiles.inspect(d["model"], d.get("profile")).tune_mt or {}
    spec = d.get("normalize") or tm.get("normalize_src") or "default"
    pipe = Pipeline.parse(spec)
    if not d.get("input"):
        raise ConfigError("--show-normalization needs --input")
    lines = read_column(d["input"], d.get("src_col", 0), d.get("header", False)) \
        if d.get("input_format") == "tsv" else read_lines(d["input"])
    print(f"pipeline: {pipe.spec}" + ("  (from the checkpoint)" if not d.get("normalize") and tm else ""))
    shown = changed = 0
    for i, l in enumerate(lines, 1):
        o = pipe(l)
        if o != l:
            changed += 1
            if shown < n:
                print(f"line {i}\n  before: {l!r}\n  after:  {o!r}")
                shown += 1
    print(f"{changed} of {len(lines)} lines changed")
    return 0


# ----------------------------------------------------------------------------- helpers
def _average_parser(sub):
    p = sub.add_parser("average", help="average checkpoints (LoRA adapters or full models)")
    p.add_argument("checkpoints", nargs="+", help="checkpoint dirs of the same run")
    p.add_argument("--out", required=True, help="output dir")
    p.add_argument("--weights", help="comma-separated weights (default uniform)")
    p.add_argument("--allow-different-runs", action="store_true")
    p.set_defaults(func=cmd_average)


def cmd_average(args):
    from .average import average_checkpoints
    w = [float(x) for x in args.weights.split(",")] if args.weights else None
    out = average_checkpoints(args.checkpoints, args.out, weights=w, allow_different_runs=args.allow_different_runs)
    print(f"wrote {out}")
    return 0


def _named(spec):
    if "=" in spec and not Path(spec).exists():
        name, _, f = spec.partition("=")
        return name, f
    return spec, spec


def _score_parser(sub):
    p = sub.add_parser("score", help="BLEU / chrF / chrF++ / TER with several systems and references")
    p.add_argument("--hyp", action="append", required=True, metavar="[NAME=]FILE", help="system output (repeatable)")
    p.add_argument("--ref", action="append", required=True, metavar="FILE", help="reference (repeatable)")
    p.add_argument("--metrics", default="bleu,chrf++")
    p.add_argument("--tokenize", default="13a", help="sacreBLEU tokenizer for BLEU")
    p.add_argument("--lowercase", action="store_true")
    p.add_argument("--subset", action="append", default=[], metavar="NAME=FILE",
                   help="score a subset: FILE has 0/1 flags or 1-based line numbers (repeatable)")
    p.add_argument("--exclude-lines", metavar="FILE", help="1-based line numbers (or 0/1 flags) to drop")
    p.add_argument("--paired-bs", nargs="?", const=1000, type=int, default=0, metavar="N",
                   help="paired bootstrap vs the first --hyp (default 1000 samples)")
    p.add_argument("--format", choices=["table", "tsv", "json"], default="table")
    p.set_defaults(func=cmd_score)


def cmd_score(args):
    from .data import read_lines
    from .scoring import format_table, read_subset, score
    systems = {}
    for h in args.hyp:
        name, f = _named(h)
        systems[name] = read_lines(f)
    refs = [read_lines(r) for r in args.ref]
    n = len(refs[0])
    subsets = {}
    for s in args.subset:
        name, _, f = s.partition("=")
        if not f:
            raise ConfigError("--subset expects NAME=FILE")
        subsets[name] = read_subset(read_lines(f), n)
    exclude = read_subset(read_lines(args.exclude_lines), n) if args.exclude_lines else None
    res = score(systems, refs, args.metrics, subsets, exclude, args.tokenize, args.lowercase, args.paired_bs)
    if args.format == "json":
        print(json.dumps(res, indent=2))
    elif args.format == "tsv":
        print(format_table(res, args.metrics).replace("  ", "\t"))
    else:
        print(format_table(res, args.metrics))
    return 0


def _mbr_parser(sub):
    p = sub.add_parser("mbr", help="MBR selection over several systems or N samples")
    p.add_argument("--out", required=True)
    p.add_argument("--hyp", action="append", default=[], metavar="[NAME=]FILE", help="candidate system (repeatable)")
    p.add_argument("--hyp-list", metavar="FILE", help="file listing candidate files, one per line")
    p.add_argument("--hyp-glob", metavar="PATTERN", help="glob for candidates, e.g. 'out.txt.s*'")
    p.add_argument("--evidence", action="append", default=[], metavar="FILE",
                   help="separate pseudo-reference systems (default: the candidates)")
    p.add_argument("--utility", choices=["bleu", "chrf", "chrf++"], default="bleu")
    p.add_argument("--weights", help="comma-separated weights of the evidence systems")
    p.add_argument("--report", metavar="FILE", help="JSON report (picks per system, per-line choices)")
    p.add_argument("--ref", action="append", default=[], help="also score the result and each candidate")
    p.add_argument("--metrics", default="bleu,chrf++")
    p.set_defaults(func=cmd_mbr)


def cmd_mbr(args):
    from .data import read_lines
    from .mbr import select
    specs = list(args.hyp)
    if args.hyp_list:
        specs += [l.strip() for l in read_lines(args.hyp_list) if l.strip() and not l.startswith("#")]
    if args.hyp_glob:
        g = sorted(glob.glob(args.hyp_glob))
        if not g:
            raise ConfigError(f"--hyp-glob {args.hyp_glob!r} matches nothing")
        specs += g
    named = [_named(s) for s in specs]
    cands = [read_lines(f) for _, f in named]
    ev = [read_lines(f) for f in args.evidence] or None
    w = [float(x) for x in args.weights.split(",")] if args.weights else None
    out, rep = select(cands, ev, args.utility, w, names=[n for n, _ in named])
    Path(args.out).write_text("".join(l + "\n" for l in out), encoding="utf-8")
    print(f"wrote {args.out}  picks: {json.dumps(rep['picks'])}")
    if args.report:
        Path(args.report).write_text(json.dumps(rep, indent=1))
    if args.ref:
        from .scoring import format_table, score
        systems = {"mbr": out, **{n: c for (n, _), c in zip(named, cands)}}
        print(format_table(score(systems, [read_lines(r) for r in args.ref], args.metrics), args.metrics))
    return 0


def _mbr_select_parser(sub):
    p = sub.add_parser("mbr-select", help="choose the systems to combine by MBR: greedy forward selection on a dev "
                                          "set (Caruana et al., 2004), with the whole curve",
                       formatter_class=argparse.RawDescriptionHelpFormatter, epilog="""\
Each system is given on the dev set (--hyp NAME=FILE) and, to apply the selection, on the test set
(--test-hyp NAME=FILE, same names). The ensemble starts from the --init best systems; each step adds the system
whose addition gives the best dev score of the MBR output. Every step is printed: this is the selection curve.
  tune-mt mbr-select --hyp a=dev.a --hyp b=dev.b --hyp c=dev.c --ref dev.en \\
    --test-hyp a=test.a --test-hyp b=test.b --test-hyp c=test.c --test-ref test.en --out test.mbr-sel.en""")
    p.add_argument("--hyp", action="append", default=[], metavar="NAME=FILE", help="a system on the dev set")
    p.add_argument("--hyp-list", metavar="FILE",
                   help="TSV, one system per line: name, dev file and (optional) test file")
    p.add_argument("--ref", action="append", default=[], required=True, help="dev reference (repeatable)")
    p.add_argument("--test-hyp", action="append", default=[], metavar="NAME=FILE",
                   help="the same system on the test set")
    p.add_argument("--test-ref", action="append", default=[], help="test reference: score every step on test")
    p.add_argument("--out", help="MBR output of the selected ensemble on the test set")
    p.add_argument("--utility", choices=["bleu", "chrf", "chrf++"], default="bleu", help="MBR utility")
    p.add_argument("--metric", choices=["bleu", "chrf", "chrf++"], default="chrf++",
                   help="corpus metric maximised on dev")
    p.add_argument("--max-size", type=int, default=20, help="ensemble size where the curve stops")
    p.add_argument("--init", type=int, default=1, help="start from the N best single systems")
    p.add_argument("--no-replacement", action="store_true", help="add each system at most once")
    p.add_argument("--size", type=int, help="use the ensemble of this size instead of the best one on dev")
    p.add_argument("--report", metavar="FILE", help="JSON: the curve, the single-system scores, the selection")
    p.add_argument("--curve", metavar="FILE", help="TSV of the curve (step, size, added, dev, test)")
    p.set_defaults(func=cmd_mbr_select)


def cmd_mbr_select(args):
    from .data import read_lines
    from .mbr import forward_selection
    dev, test = {}, {}
    for spec in args.hyp:
        n, f = _named(spec)
        dev[n] = f
    for spec in args.test_hyp:
        n, f = _named(spec)
        test[n] = f
    if args.hyp_list:
        for line in read_lines(args.hyp_list):
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 2:
                raise ConfigError(f"{args.hyp_list}: expected name<TAB>dev file[<TAB>test file]: {line!r}")
            dev[cols[0]] = cols[1]
            if len(cols) > 2 and cols[2]:
                test[cols[0]] = cols[2]
    names = list(dev)
    if test and set(test) != set(names):
        raise ConfigError(f"test systems {sorted(set(test) ^ set(names))} have no dev (or test) counterpart")
    if args.out and not test:
        raise ConfigError("--out needs the systems on the test set (--test-hyp or a third --hyp-list column)")
    if args.test_ref and not test:
        raise ConfigError("--test-ref needs --test-hyp")
    log.info("%d systems; utility %s, metric %s", len(names), args.utility, args.metric)
    res = forward_selection(
        [read_lines(dev[n]) for n in names], [read_lines(r) for r in args.ref], args.utility, args.metric,
        args.max_size, args.init, not args.no_replacement, names,
        [read_lines(test[n]) for n in names] if test else None,
        [read_lines(r) for r in args.test_ref] or None, args.size,
        progress=lambda split, a, b: log.info("%s utility matrix: %d/%d systems", split, a, b))
    has_test = "test" in res["steps"][0]
    w = max(len(n) for n in names)
    print("single systems (dev):  " + "  ".join(f"{n} {v:.2f}" for n, v in
                                              sorted(res["single"].items(), key=lambda x: -x[1])))
    print(f"{'step':>4} {'size':>4}  {'added':<{w}}  {'dev':>6}" + (f"  {'test':>6}" if has_test else "")
          + "  members")
    for st in res["steps"]:
        mark = "*" if st["step"] == res["selected"] else " "
        mem = " ".join(f"{n}x{c}" if c > 1 else n for n, c in st["members"].items())
        print(f"{st['step']:>4} {st['size']:>4}{mark} {st['added']:<{w}}  {st['dev']:6.2f}"
              + (f"  {st['test']:6.2f}" if has_test else "") + f"  {mem}")
    print(f"selected: step {res['selected']} ({args.metric} on dev), members {json.dumps(res['members'])}")
    if args.curve:
        with open(args.curve, "w") as f:
            f.write("step\tsize\tadded\tdev" + ("\ttest" if has_test else "") + "\tmembers\n")
            for st in res["steps"]:
                f.write(f"{st['step']}\t{st['size']}\t{st['added']}\t{st['dev']}"
                        + (f"\t{st['test']}" if has_test else "") + f"\t{json.dumps(st['members'])}\n")
    out = res.pop("test_output")
    if args.out:
        Path(args.out).write_text("".join(l + "\n" for l in out), encoding="utf-8")
        print(f"wrote {args.out}")
    if args.report:
        Path(args.report).write_text(json.dumps(res, indent=1))
    return 0


# ----------------------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(prog="tune-mt", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"tune-mt {__version__}")
    p.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="cmd", required=True)
    _train_parser(sub)
    _infer_parser(sub)
    _average_parser(sub)
    _score_parser(sub)
    _mbr_parser(sub)
    _mbr_select_parser(sub)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    level = logging.WARNING if args.quiet else logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="[tune-mt %(asctime)s] %(message)s", datefmt="%H:%M:%S")
    try:
        return args.func(args) or 0
    except TuneMTError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
