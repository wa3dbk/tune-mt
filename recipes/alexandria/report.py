#!/usr/bin/env python
"""Turn `tune-mt score --format json` output (combine_score.sh) into Markdown tables."""

import json
import sys

r = json.load(open(sys.argv[1]))
systems = r["systems"]
pb = r.get("paired_bs", {})
countries = sorted(k for k in next(iter(systems.values())) if len(k) == 2 and k.isupper())
rank = sorted(systems, key=lambda s: -systems[s]["all"]["chrf++"]["score"])


def sc(s, sub, m):
    return f"{systems[s][sub][m]['score']:.1f}" if sub in systems[s] else "–"


print(f"Public test, {systems[rank[0]]['all']['lines']} turns, one reference. "
      f"Paired bootstrap ({pb.get('samples', 0)} samples) against `{pb.get('baseline', '')}`.\n")
print("| system | chrF++ | BLEU | chrF++ seen | chrF++ unseen (LY, SD) | Δ chrF++ (p) |")
print("|---|---:|---:|---:|---:|---:|")
for s in rank:
    d = pb.get("systems", {}).get(s, {}).get("chrf++")
    delta = f"{d['delta']:+.1f} ({d['p_value']:.3f})" if d else "baseline" if s == pb.get("baseline") else ""
    print(f"| {s} | {sc(s, 'all', 'chrf++')} | {sc(s, 'all', 'bleu')} | {sc(s, 'seen', 'chrf++')} | "
          f"{sc(s, 'unseen', 'chrf++')} | {delta} |")
print("\nchrF++ per country:\n")
print("| system | " + " | ".join(countries) + " |")
print("|---|" + "---:|" * len(countries))
for s in rank:
    print(f"| {s} | " + " | ".join(sc(s, c, "chrf++") for c in countries) + " |")
print("\n" + "  \n".join(f"{m}: `{sig}`" for m, sig in r["signature"].items()))
