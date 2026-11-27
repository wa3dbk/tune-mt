"""Minimum Bayes risk selection: for each segment, pick the candidate with the highest expected utility against
the other candidates (or a separate evidence pool). Works for system combination (outputs of different systems)
and for sample-based MBR (N samples of one system)."""

from __future__ import annotations

from .errors import ConfigError

UTILITIES = ("bleu", "chrf", "chrf++")


def _utility(name):
    from sacrebleu.metrics import BLEU, CHRF
    if name == "bleu":
        m = BLEU(effective_order=True)
    elif name == "chrf":
        m = CHRF()
    elif name == "chrf++":
        m = CHRF(word_order=2)
    else:
        raise ConfigError(f"unknown utility {name!r}; choose from {', '.join(UTILITIES)}")
    return lambda hyp, ref: m.sentence_score(hyp, [ref]).score


def select(candidates: list, evidence: list | None = None, utility="bleu", weights: list | None = None,
           names: list | None = None):
    """candidates: list of systems, each a list of lines (all the same length).
    evidence: optional separate pseudo-reference systems; default = the candidates themselves (a candidate is
    never compared with itself). weights: per evidence system (default uniform).
    Returns (selected_lines, report) where report has the picks per system and per-line choices."""
    if len(candidates) < 2 or (evidence is None and len(candidates) < 3):
        raise ConfigError("MBR needs at least 3 candidate systems (or 2 with a separate evidence pool)")
    n = len(candidates[0])
    ev = candidates if evidence is None else evidence
    for s in list(candidates) + list(ev):
        if len(s) != n:
            raise ConfigError(f"all systems must have the same number of lines ({n})")
    w = list(weights) if weights else [1.0] * len(ev)
    if len(w) != len(ev):
        raise ConfigError(f"{len(w)} weights for {len(ev)} evidence systems")
    u = _utility(utility)
    names = names or [f"sys{k}" for k in range(len(candidates))]
    picks = [0] * len(candidates)
    choice, out, util = [], [], []
    same = evidence is None
    for i in range(n):
        best, best_u = 0, float("-inf")
        for j, c in enumerate(candidates):
            tot = wsum = 0.0
            for k, e in enumerate(ev):
                if same and k == j:
                    continue
                tot += w[k] * u(c[i], e[i])
                wsum += w[k]
            val = tot / wsum if wsum else 0.0
            if val > best_u:
                best, best_u = j, val
        picks[best] += 1
        choice.append(best)
        util.append(round(best_u, 3))
        out.append(candidates[best][i])
    report = {"utility": utility, "lines": n, "picks": dict(zip(names, picks)), "choice": choice,
              "expected_utility": util}
    return out, report
