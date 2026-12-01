#!/usr/bin/env python
"""Download Alexandria (UBC-NLP/alexandria on the Hugging Face Hub) and write tune-mt files, dialect -> English.

    pip install datasets
    python recipes/alexandria/prepare_data.py --out data/alexandria

Writes (one line per conversation turn, conversations kept in order):
  train.tsv              header: dialect, english, conv, country, domain  (all countries with a train split)
  {dev,devsmall,test}.ar source turns (dialectal Arabic)
  {dev,devsmall,test}.en English references
  {dev,devsmall,test}.groups  conversation ids (context never crosses conversations)
  {dev,devsmall,test}.country country code per line
  subsets/test.<CC>, subsets/test.seen, subsets/test.unseen   0/1 flags for `tune-mt score --subset`
  stats.json

devsmall is the first conversations of each country's dev split, at least --devsmall-turns turns per country. It is
cheap enough to compare several checkpoints. `test` is Alexandria's Public Test split. Libya (LY) and Sudan (SD) have
only a test split, so they measure dialects that were not seen in training.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

COUNTRIES = ["EG", "JO", "LB", "LY", "MA", "MR", "OM", "PS", "SA", "SD", "SY", "TN", "YE"]


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t or "").strip()  # TSV-safe: no tabs/newlines inside a field


def turns(conv, country):
    """Yield (dialect, english, group, country, domain) for each turn of one conversation."""
    eng, dia = conv["english_conversation"], conv["dialectal_conversation"]
    if len(eng) != len(dia):
        raise ValueError(f"{country} {conv['conv_id']}: {len(eng)} English vs {len(dia)} dialect turns")
    eng = sorted(eng, key=lambda t: t["turn_order"])
    dia = sorted(dia, key=lambda t: t["turn_order"])
    for e, d in zip(eng, dia):
        yield clean(d["text"]), clean(e["text"]), f"{country}:{conv['conv_id']}", country, conv["domain"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/alexandria")
    ap.add_argument("--countries", default=",".join(COUNTRIES), help="comma-separated country codes")
    ap.add_argument("--devsmall-turns", type=int, default=100, help="turns per country in devsmall")
    ap.add_argument("--dataset", default="UBC-NLP/alexandria")
    a = ap.parse_args()
    from datasets import load_dataset

    out = Path(a.out)
    (out / "subsets").mkdir(parents=True, exist_ok=True)
    countries = a.countries.split(",")
    split_rows = {"train": [], "dev": [], "test": []}
    devsmall, dropped = [], Counter()
    for c in countries:
        for split in split_rows:
            try:
                ds = load_dataset(a.dataset, name=c, split=split)
            except ValueError:  # the config has no such split (LY and SD are test-only)
                continue
            n_before = len(split_rows[split])
            for conv in ds:
                rows = [r for r in turns(conv, c)]
                keep = [r for r in rows if r[0] and r[1]]
                dropped[split] += len(rows) - len(keep)
                split_rows[split] += keep
                if split == "dev" and sum(r[3] == c for r in devsmall) < a.devsmall_turns:
                    devsmall += keep
            print(f"{c} {split}: {len(split_rows[split]) - n_before} turns")
    split_rows["devsmall"] = devsmall

    with open(out / "train.tsv", "w", encoding="utf-8") as f:
        f.write("dialect\tenglish\tconv\tcountry\tdomain\n")
        for r in split_rows["train"]:
            f.write("\t".join(r) + "\n")
    seen = sorted({r[3] for r in split_rows["train"]})
    for split in ("dev", "devsmall", "test"):
        rows = split_rows[split]
        for ext, col in (("ar", 0), ("en", 1), ("groups", 2), ("country", 3)):
            (out / f"{split}.{ext}").write_text("".join(r[col] + "\n" for r in rows), encoding="utf-8")
    test = split_rows["test"]
    for c in sorted({r[3] for r in test}):
        (out / "subsets" / f"test.{c}").write_text("".join(("1" if r[3] == c else "0") + "\n" for r in test))
    (out / "subsets" / "test.seen").write_text("".join(("1" if r[3] in seen else "0") + "\n" for r in test))
    (out / "subsets" / "test.unseen").write_text("".join(("0" if r[3] in seen else "1") + "\n" for r in test))

    stats = {s: {"turns": len(r), "conversations": len({x[2] for x in r}),
                 "countries": dict(sorted(Counter(x[3] for x in r).items()))} for s, r in split_rows.items()}
    stats["countries_in_train"] = seen
    stats["dropped_empty_turns"] = dict(dropped)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({s: v["turns"] for s, v in stats.items() if isinstance(v, dict) and "turns" in v}))
    print(f"wrote {out}/  (train countries: {' '.join(seen)})")


if __name__ == "__main__":
    main()
