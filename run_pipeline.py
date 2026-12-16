"""End-to-end pipeline runner.

  python run_pipeline.py                         # everything: data -> train -> predict -> evaluate -> analysis
  python run_pipeline.py --stages data
  python run_pipeline.py --stages train predict --models nllb600m banglat5
  python run_pipeline.py --stages evaluate analysis

Stages
  data      modeling/data_prep.py          curate xlsx -> data/processed/, data figures
  train     modeling/train.py              one multi-view model per backbone -> checkpoints + training curves
  predict   inference/predict_test.py      test-set translations (+ copy baseline)
  evaluate  result/evaluate.py             sentence-level metrics -> result/metrics/
  analysis  result/analysis.py             tables + figures -> result/tables, result/figures
            modeling/report_models.py      pipeline/direction diagrams, training curves, model comparison
            result/build_readme.py         paste generated tables into result/README.md + research_paper/README.md
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, USE_TF="0", TRANSFORMERS_NO_TF="1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="3",
           HF_HUB_DISABLE_SYMLINKS_WARNING="1")


def run(args, log_name=None):
    cmd = [sys.executable] + [str(a) for a in args]
    print(">>", " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    if log_name:
        (ROOT / "modeling" / "logs").mkdir(parents=True, exist_ok=True)
        with open(ROOT / "modeling" / "logs" / log_name, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=ROOT, env=ENV)
    print(f"   exit {r.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)
    if r.returncode:
        raise SystemExit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=["data", "train", "predict", "evaluate", "analysis"])
    ap.add_argument("--models", nargs="*", default=["nllb600m", "banglat5", "byt5small"])
    a = ap.parse_args()
    if "data" in a.stages:
        run(["modeling/data_prep.py"], "data_prep.log")
    for m in a.models:
        if "train" in a.stages:
            run(["modeling/train.py", "--model", m], f"train_{m}.log")
        if "predict" in a.stages:
            run(["inference/predict_test.py", "--model", m], f"predict_{m}.log")
    if "predict" in a.stages:
        run(["inference/predict_test.py", "--model", "copy"], "predict_copy.log")
    if "evaluate" in a.stages:
        run(["result/evaluate.py"], "evaluate.log")
    if "analysis" in a.stages:
        run(["result/analysis.py"], "analysis.log")
        run(["modeling/report_models.py"], "report_models.log")
        run(["result/build_readme.py"], "build_readme.log")


if __name__ == "__main__":
    main()
