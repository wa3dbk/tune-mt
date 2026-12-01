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


# ----------------------------------------------------------------------------- ensemble selection
def utility_matrix(systems: list, utility="bleu", progress=None):
    """U[a, b, i] = sentence utility of system a's line i with system b's line i as pseudo-reference (a != b).
    The diagonal is 0: a candidate is never compared with itself. Cost: S*(S-1)*lines sentence scores."""
    import numpy as np
    u = _utility(utility)
    s, n = len(systems), len(systems[0])
    mat = np.zeros((s, s, n), dtype=np.float32)
    for a in range(s):
        for b in range(s):
            if a != b:
                mat[a, b] = [100.0 if x and x == y else u(x, y) for x, y in zip(systems[a], systems[b])]
        if progress:
            progress(a + 1, s)
    return mat


def mbr_choice(mat, counts):
    """Per-line index of the system that weighted MBR picks among the members (counts[k] > 0), with each member
    weighted by its count as evidence. Same result as select(members, weights=counts of the members)."""
    import numpy as np
    counts = np.asarray(counts, dtype=np.float64)
    idx = np.flatnonzero(counts)
    n = mat.shape[2]
    if len(idx) == 1:
        return np.full(n, idx[0])
    num = np.einsum("akn,k->an", mat[idx][:, idx].astype(np.float64), counts[idx])
    val = num / (counts[idx].sum() - counts[idx])[:, None]
    return idx[np.argmax(val, axis=0)]  # ties -> the first member, as in select()


class _CorpusScorer:
    """Corpus metric of any per-line mix of systems, from sacreBLEU's per-segment sufficient statistics."""

    def __init__(self, systems, refs, metric):
        import numpy as np
        from .scoring import make_metric
        self.m = make_metric(metric)
        self.stats = np.stack([np.array(self.m._extract_corpus_statistics(h, refs), dtype=np.float64)
                               for h in systems])  # (S, n, d)
        self.lines = np.arange(self.stats.shape[1])

    def __call__(self, choice):
        return self.m._compute_score_from_stats(list(self.stats[choice, self.lines].sum(0))).score


def forward_selection(dev: list, refs: list, utility="bleu", metric="chrf++", max_size: int = 20, init: int = 1,
                      replacement: bool = True, names: list | None = None, test: list | None = None,
                      test_refs: list | None = None, size: int | None = None, progress=None):
    """Greedy forward ensemble selection (Caruana et al., 2004) of the systems combined by MBR.

    dev: systems (lists of lines) on a held-out set, with references `refs` (list of reference streams).
    The ensemble starts from the `init` best single systems on dev ("sorted initialisation"). At every step, the
    system whose addition gives the best corpus `metric` of the MBR output on dev is added; with `replacement`, a
    system can be added again, which raises its weight as evidence. The best addition is taken even when it lowers
    the dev score (e.g. the second member: MBR between 2 systems is a poor consensus), and re-adding the only
    member, which changes nothing, is skipped. Every step is recorded, so the result is the whole curve up to
    `max_size` members. The selected ensemble is the earliest step with the best dev score, or
    the step of `size` members.
    test: the same systems on another set (optional). The ensemble of every step is also applied there, scored
    with `test_refs` if given, and the MBR output of the selected ensemble is returned.

    Returns {"steps": [{"step", "size", "added", "members", "dev", "test"?}], "selected": step index,
    "members": {name: count}, "test_output": lines or None}."""
    import numpy as np
    s = len(dev)
    names = list(names or [f"sys{k}" for k in range(s)])
    if s < 2:
        raise ConfigError("ensemble selection needs at least 2 systems")
    if len(set(names)) != s:
        raise ConfigError("system names must be unique")
    if not refs:
        raise ConfigError("ensemble selection needs references for the dev set")
    n = len(dev[0])
    for nm, h in zip(names, dev):
        if len(h) != n:
            raise ConfigError(f"{nm}: {len(h)} dev lines, expected {n}")
    if not replacement:
        max_size = min(max_size, s)
    init = max(1, min(init, s, max_size))
    scorer = _CorpusScorer(dev, refs, metric)
    mat = utility_matrix(dev, utility, progress and (lambda a, b: progress("dev", a, b)))
    single = [scorer(np.full(n, k)) for k in range(s)]
    counts = np.zeros(s, dtype=int)
    steps = []
    for k in np.argsort(single, kind="stable")[::-1][:init]:
        counts[k] += 1
        steps.append({"added": names[k], "counts": counts.copy(), "dev": scorer(mbr_choice(mat, counts))})
    while counts.sum() < max_size:
        best = None
        for k in range(s):
            if (not replacement and counts[k]) or counts[k] == counts.sum():
                continue  # re-adding the only member changes nothing: skip, so the curve keeps moving
            c = counts.copy()
            c[k] += 1
            sc = scorer(mbr_choice(mat, c))
            if best is None or sc > best[1]:
                best = (k, sc)
        if best is None:
            break
        counts[best[0]] += 1
        steps.append({"added": names[best[0]], "counts": counts.copy(), "dev": best[1]})
    devs = [st["dev"] for st in steps]
    if size is not None:
        sel = next((i for i, st in enumerate(steps) if st["counts"].sum() == size), None)
        if sel is None:
            raise ConfigError(f"--size {size} is outside the curve ({init}..{int(steps[-1]['counts'].sum())})")
    else:
        sel = int(np.argmax(devs))
    test_out = None
    if test is not None:
        if len(test) != s:
            raise ConfigError(f"{len(test)} test systems for {s} dev systems")
        tmat = utility_matrix(test, utility, progress and (lambda a, b: progress("test", a, b)))
        tscorer = _CorpusScorer(test, test_refs, metric) if test_refs else None
        for i, st in enumerate(steps):
            ch = mbr_choice(tmat, st["counts"])
            if tscorer:
                st["test"] = tscorer(ch)
            if i == sel:
                test_out = [test[k][j] for j, k in enumerate(ch)]
    out = []
    for i, st in enumerate(steps):
        c = st.pop("counts")
        d = {"step": i + 1, "size": int(c.sum()), "added": st["added"],
             "members": {names[k]: int(c[k]) for k in np.flatnonzero(c)}, "dev": round(st["dev"], 2)}
        if "test" in st:
            d["test"] = round(st["test"], 2)
        out.append(d)
    return {"utility": utility, "metric": metric, "replacement": replacement, "init": init,
            "single": {nm: round(v, 2) for nm, v in zip(names, single)}, "steps": out, "selected": sel + 1,
            "members": out[sel]["members"], "test_output": test_out}
