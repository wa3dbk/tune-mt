"""Corpus scoring with sacreBLEU: several systems, several references, subsets, paired bootstrap."""

from __future__ import annotations

import random

from .errors import ConfigError

METRICS = ("bleu", "chrf", "chrf++", "ter")


def make_metric(name, tokenize="13a", lowercase=False):
    from sacrebleu.metrics import BLEU, CHRF, TER
    if name == "bleu":
        return BLEU(tokenize=tokenize, lowercase=lowercase)
    if name == "chrf":
        return CHRF(lowercase=lowercase)
    if name == "chrf++":
        return CHRF(word_order=2, lowercase=lowercase)
    if name == "ter":
        return TER(case_sensitive=not lowercase)
    raise ConfigError(f"unknown metric {name!r}; choose from {', '.join(METRICS)}")


def parse_metrics(metrics):
    ms = [m.strip() for m in metrics.split(",")] if isinstance(metrics, str) else list(metrics)
    for m in ms:
        if m not in METRICS:
            raise ConfigError(f"unknown metric {m!r}; choose from {', '.join(METRICS)}")
    return ms


def read_subset(spec_lines: list[str], n: int) -> list[int]:
    """A subset file holds either n flags (0/1, one per line) or 1-based line numbers."""
    vals = [v.strip() for v in spec_lines if v.strip()]
    if len(spec_lines) == n and set(vals) <= {"0", "1"}:
        return [i for i, v in enumerate(spec_lines) if v.strip() == "1"]
    try:
        idx = sorted({int(v) - 1 for v in vals})
    except ValueError:
        raise ConfigError("a subset file must hold 0/1 flags (one per line) or 1-based line numbers")
    if idx and (idx[0] < 0 or idx[-1] >= n):
        raise ConfigError(f"subset line numbers must be within 1..{n}")
    return idx


def _corpus(metric, hyps, refs_t):
    s = metric.corpus_score(hyps, refs_t)
    d = {"score": round(s.score, 2)}
    if hasattr(s, "sys_len"):
        d["sys_len"], d["ref_len"] = s.sys_len, s.ref_len
        d["len_ratio"] = round(s.sys_len / max(1, s.ref_len), 3)
    return d


def score(systems: dict, refs: list, metrics="bleu,chrf++", subsets: dict | None = None,
          exclude: list | None = None, tokenize="13a", lowercase=False, paired_bs: int = 0, seed=12345) -> dict:
    """systems: {name: list of hypothesis lines}; refs: list of reference streams (each a list of lines).
    subsets: {name: list of 0-based indices}; exclude: 0-based indices dropped everywhere.
    paired_bs: if > 0, paired bootstrap resampling of every system against the first one.
    Returns {"systems": {name: {metric: {...}, "subsets": {sub: {metric: {...}}}}}, "signature": {...}}."""
    if not refs:
        raise ConfigError("at least one reference is needed")
    ms = parse_metrics(metrics)
    n = len(refs[0])
    for k, r in enumerate(refs):
        if len(r) != n:
            raise ConfigError(f"reference {k + 1} has {len(r)} lines, reference 1 has {n}")
    for name, h in systems.items():
        if len(h) != n:
            raise ConfigError(f"{name}: {len(h)} lines but the references have {n}")
    keep = sorted(set(range(n)) - set(exclude or []))
    subsets = {"all": keep, **{k: [i for i in v if i in set(keep)] for k, v in (subsets or {}).items()}}
    out = {"systems": {}, "signature": {}}
    metric_objs = {m: make_metric(m, tokenize, lowercase) for m in ms}
    for name, h in systems.items():
        res = {}
        for sub, idx in subsets.items():
            hy = [h[i] for i in idx]
            rt = [[r[i] for i in idx] for r in refs]
            res[sub] = {m: _corpus(mo, hy, rt) for m, mo in metric_objs.items()}
            res[sub]["lines"] = len(idx)
        out["systems"][name] = res
    for m, mo in metric_objs.items():
        out["signature"][m] = str(mo.get_signature())
    if paired_bs and len(systems) > 1:
        out["paired_bs"] = _paired_bootstrap(systems, refs, keep, metric_objs, paired_bs, seed)
    return out


def _paired_bootstrap(systems, refs, idx, metric_objs, n_samples, seed):
    """p-value = share of resamples where the system does not beat the baseline by the observed sign
    (Koehn 2004). Uses sacreBLEU's per-segment sufficient statistics."""
    import numpy as np
    names = list(systems)
    base = names[0]
    rng = random.Random(seed)
    m = len(idx)
    samples = [[rng.randrange(m) for _ in range(m)] for _ in range(n_samples)]
    res = {}
    for metric, mo in metric_objs.items():
        rt = [[r[i] for i in idx] for r in refs]
        stats = {s: np.array(mo._extract_corpus_statistics([systems[s][i] for i in idx], rt), dtype=float)
                 for s in names}
        sign = -1 if metric == "ter" else 1
        score_of = lambda st: mo._compute_score_from_stats(list(st.sum(0))).score
        b_scores = [score_of(stats[base][s]) for s in samples]
        for s in names[1:]:
            delta = sign * (score_of(stats[s]) - score_of(stats[base]))
            wins = 0
            for k, smp in enumerate(samples):
                d = sign * (score_of(stats[s][smp]) - b_scores[k])
                wins += (d > 0) if delta > 0 else (d < 0)
            res.setdefault(s, {})[metric] = {"delta": round(sign * delta, 2),
                                             "p_value": round(1 - wins / n_samples, 4)}
    return {"baseline": base, "samples": n_samples, "systems": res}


def format_table(result: dict, metrics) -> str:
    ms = parse_metrics(metrics)
    rows = []
    hdr = ["system", "subset", "lines"] + [m for m in ms] + (["len"] if "bleu" in ms else [])
    for name, subs in result["systems"].items():
        for sub, r in subs.items():
            row = [name, sub, str(r["lines"])] + [f"{r[m]['score']:.2f}" for m in ms]
            if "bleu" in ms:
                row.append(f"{r['bleu']['len_ratio']:.3f}")
            rows.append(row)
    if "paired_bs" in result:
        pb = result["paired_bs"]
        for s, d in pb["systems"].items():
            rows.append([f"{s} vs {pb['baseline']}", "p-value", str(pb["samples"])] +
                        [f"{d[m]['delta']:+.2f} p={d[m]['p_value']:.3f}" for m in ms] +
                        ([""] if "bleu" in ms else []))
    w = [max(len(x) for x in col) for col in zip(hdr, *rows)]
    line = lambda r: "  ".join(x.ljust(w[i]) if i < 2 else x.rjust(w[i]) for i, x in enumerate(r))
    return "\n".join([line(hdr)] + [line(r) for r in rows])
