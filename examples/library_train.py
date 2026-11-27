#!/usr/bin/env python
"""Train with the Python API: a callback that prints the loss, then extend the run with resume=True.

  python examples/library_train.py --model facebook/nllb-200-distilled-600M --finetune lora \
      --src-lang acm_Arab --tgt-lang eng_Latn --train examples/data/train.tsv --output-dir runs/lib --steps 40
"""
import argparse
import logging

import tune_mt as tm


class PrintLoss(tm.Callback):
    def on_log(self, step, metrics):
        print(f"  [callback] step {step}: loss {metrics['loss']:.4f}")

    def on_save(self, step, path):
        print(f"  [callback] saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--src-lang", required=True)
    ap.add_argument("--tgt-lang", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--finetune", default=None)
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")

    cfg = tm.TrainConfig(
        model=a.model,
        train=[tm.DataSource(a.train, columns={"src": 0, "tgt": 1, "group": 2})],
        src_lang=a.src_lang, tgt_lang=a.tgt_lang,          # always set the language pair explicitly
        finetune=a.finetune, output_dir=a.output_dir,
        steps=a.steps // 2, batch_size=4, log_every=2, save_steps=[a.steps // 2],
        normalize="default",                               # the default pipeline, written out for clarity
        progress=False,
    )
    first = tm.train(cfg, callbacks=[PrintLoss()])
    print("first half done:", first.checkpoints)

    # Extend the same run: raise `steps` and resume (optimizer, scheduler and RNG state are restored).
    cfg.steps = a.steps
    second = tm.train(cfg, resume=True, callbacks=[PrintLoss()])
    print("finished at step", second.last_step, "->", second.final_dir)


if __name__ == "__main__":
    main()
