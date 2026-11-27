#!/usr/bin/env python
"""Inference with the Python API: keep a model loaded, translate, sample, MBR-select, score.

  python examples/library_translate.py --model runs/nllb-lora/checkpoint-20 \
      --src-lang acm_Arab --tgt-lang eng_Latn --input examples/data/dev.ar --ref examples/data/dev.en
"""
import argparse
import json
import logging

import tune_mt as tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--src-lang", required=True)
    ap.add_argument("--tgt-lang", required=True)
    ap.add_argument("--samples", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")

    lines = open(a.input, encoding="utf-8").read().splitlines()
    refs = open(a.ref, encoding="utf-8").read().splitlines()

    with tm.Translator.load(a.model, src_lang=a.src_lang, tgt_lang=a.tgt_lang, progress=False) as tr:
        print("settings:", json.dumps({k: v for k, v in tr.settings().items() if k != "prompt"}, ensure_ascii=False))
        best = tr.translate(lines)                       # default decoding (greedy for LLMs, beam for NLLB)
        samples = tr.sample(lines, n=a.samples)          # one list of n samples per line

    # MBR over the samples: candidates are "systems", i.e. sample k of every line
    systems = [[s[k] for s in samples] for k in range(a.samples)]
    mbr, report = tm.mbr.select(systems, utility="bleu")
    print("MBR picks per sample index:", report["picks"])

    res = tm.score({"default": best, "mbr": mbr, "sample0": systems[0]}, [refs], metrics="bleu,chrf++")
    for name, r in res["systems"].items():
        print(f"{name:8s} BLEU {r['all']['bleu']['score']:6.2f}  chrF++ {r['all']['chrf++']['score']:6.2f}")
    for src, hyp in list(zip(lines, best))[:3]:
        print(f"  {src}\n  -> {hyp}")


if __name__ == "__main__":
    main()
