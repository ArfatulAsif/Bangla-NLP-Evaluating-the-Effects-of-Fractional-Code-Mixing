"""Generate test-set translations for every evaluation direction.

Usage
  python inference/predict_test.py --model nllb600m              # trained multi-view model
  python inference/predict_test.py --model banglat5
  python inference/predict_test.py --model byt5small
  python inference/predict_test.py --model copy                  # copy baseline (no model)
  python inference/predict_test.py --model nllb600m --directions C3-C6,C4-C7 --limit 50

Output: inference/outputs/<model>__<run>/predictions.csv (+ meta.json)
  columns: uid, tier, ratio_bin, en_ratio, n_en, direction, src_view, tgt_view, source, reference, hypothesis
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling.textutils import normalize  # noqa: E402

KEEP = ["uid", "tier", "ratio_bin", "en_ratio", "n_en", "n_words"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS) + ["copy"])
    ap.add_argument("--run", default="multiview")
    ap.add_argument("--split", default="test")
    ap.add_argument("--directions", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="only the first N sentences (debug)")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--num_beams", type=int, default=None)
    args = ap.parse_args()

    if args.directions == "auto":
        directions = C.BYT5_DIRECTIONS if args.model == "byt5small" else C.EVAL_DIRECTIONS
    else:
        directions = [tuple(x.split("-")) for x in args.directions.split(",")]

    df = pd.read_csv(C.PROCESSED_CSV)
    df = df[df.split == args.split].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    run = "baseline" if args.model == "copy" else args.run
    out_dir = C.PRED_DIR / f"{args.model}__{run}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tok = None
    if args.model != "copy":
        from modeling import models as M
        model, tok = M.load_trained(args.model, args.run)
        bs = args.batch_size or (24 if args.model == "byt5small" else 32)

    frames, timing = [], {}
    for s, t in directions:
        t0 = time.time()
        if args.model == "copy":
            hyps = [normalize(x) for x in df[s]]
        else:
            hyps = M.generate(model, tok, args.model, df[s].tolist(), s, t, batch_size=bs,
                              num_beams=args.num_beams)
        timing[C.direction_name(s, t)] = time.time() - t0
        f = df[KEEP].copy()
        f["direction"], f["src_view"], f["tgt_view"] = C.direction_name(s, t), s, t
        f["source"], f["reference"], f["hypothesis"] = df[s].values, df[t].values, hyps
        frames.append(f)
        print(f"{args.model} {s}->{t}: {len(f)} sentences in {timing[C.direction_name(s, t)]:.1f}s", flush=True)
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    meta = dict(model=args.model, run=run, split=args.split, n_sentences=len(df),
                directions=[C.direction_name(*d) for d in directions], seconds=timing,
                num_beams=None if args.model == "copy" else (args.num_beams or C.MODELS[args.model]["num_beams"]))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("->", out_dir / "predictions.csv")


if __name__ == "__main__":
    main()
