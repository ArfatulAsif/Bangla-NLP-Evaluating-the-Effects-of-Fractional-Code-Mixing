"""Modeling reports: pipeline diagram, multi-view direction graph, combined training curves and a
model comparison table, generated from config + modeling/reports/<model>__<run>/ logs.

Usage: python modeling/report_models.py
Outputs: modeling/reports/{pipeline_diagram, direction_graph, training_curves_all, model_comparison}.png
         modeling/reports/model_comparison.md|csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling import plotstyle as P  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

P.apply()
OUT = C.MODELING_REPORTS


def box(ax, x, y, w, h, title, body, fc="#f4f8fe", ec="#84b9f3"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=fc, ec=ec, lw=1))
    ax.text(x + 0.012, y + h - 0.03, title, fontsize=9.5, fontweight="semibold", color=P.INK, va="top")
    ax.text(x + 0.012, y + h - 0.085, body, fontsize=7.6, color=P.INK2, va="top", linespacing=1.45)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, color=P.INK2, lw=1.1))


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(13, 3.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    W, H, Y = 0.122, 0.6, 0.12
    xs = [0.012 + i * 0.165 for i in range(6)]
    items = [
        ("1  Data (SylMix-9)", "dataset.xlsx, 5 sheets\n= 1–5 English words\n5,000 sent. × 9 views\nC1–C5 Bangla / English\nC6–C9 Sylheti"),
        ("2  Curation", "NFC + whitespace\nC7/C9 swap repair (272)\nLaBSE + overlap checks\ngarbled-script filter\n→ 4,791 sentences\ngrouped stratified split\n75 / 5 / 20"),
        ("3  Multi-view pairs", "14 directions\nC1,C2 → C6,C8\nC3,C4 → C6,C7,C8,C9\nC5 → C6,C8\ncontrol tag “[Cs->Ct]”\n≈50k training pairs"),
        ("4  Backbones", "NLLB-200 600M + LoRA\n(subword, multilingual)\nBanglaT5 full FT\n(subword, Bangla)\nByT5-small full FT\n(byte-level)\n+ copy baseline"),
        ("5  Inference", "beam 4 (subword)\ngreedy (byte)\n955 test sentences\n× 14 directions"),
        ("6  Evaluation", "chrF++, BLEU, LaBSE\nEnglish retention / UER\ndialect markers, leakage\nslot vs context recall\nword count & ratio bins\ncounterfactual Δ"),
    ]
    for i, (x, (t, b)) in enumerate(zip(xs, items)):
        box(ax, x, Y, W, H, t, b, fc="#f4f8fe" if i != 3 else "#eef5fe", ec="#84b9f3" if i != 3 else "#257de0")
        if i < len(xs) - 1:
            arrow(ax, x + W + 0.012, Y + H / 2, xs[i + 1] - 0.012, Y + H / 2)
    ax.text(0.005, 0.96, "SylMix-9 modeling pipeline", fontsize=12.5, fontweight="semibold", color=P.INK)
    ax.text(0.005, 0.86, "every box is a script: data_prep.py → train.py → predict_test.py → evaluate.py → "
                          "analysis.py (run_pipeline.py runs them all)", fontsize=8.8, color=P.INK2)
    P.save(fig, OUT / "pipeline_diagram.png")


def direction_graph():
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.axis("off")
    ax.set_xlim(-0.1, 1.15)
    ax.set_ylim(-0.6, 5.0)
    src = ["C1", "C2", "C3", "C4", "C5"]
    tgt = ["C6", "C7", "C8", "C9"]
    sy = {s: 4.2 - i * 1.0 for i, s in enumerate(src)}
    ty = {t: 3.8 - i * 1.15 for i, t in enumerate(tgt)}
    core = set(C.CORE_DIRECTIONS)
    cf = {(c, t) for m, c, t in C.COUNTERFACTUAL_PAIRS}
    for s, t in C.TRAIN_DIRECTIONS:
        col = P.SLOTS[0] if (s, t) in core else (P.SLOTS[1] if (s, t) in cf else P.NEUTRAL)
        lw = 2.0 if (s, t) in core else 1.3
        ax.add_patch(FancyArrowPatch((0.25, sy[s]), (0.75, ty[t]), arrowstyle="-|>", mutation_scale=10, color=col,
                                     lw=lw, alpha=0.9, connectionstyle="arc3,rad=0.0", shrinkA=4, shrinkB=6))
    for s in src:
        v = C.VIEWS[s]
        ax.text(0.24, sy[s], f"{s}  {v['name']}", ha="right", va="center", fontsize=8.8, color=P.INK)
    for t in tgt:
        v = C.VIEWS[t]
        ax.text(0.76, ty[t], f"{t}  {v['name']}", ha="left", va="center", fontsize=8.8, color=P.INK)
    ax.text(-0.1, 4.85, "Multi-view training directions (one model, control tag [Cs->Ct])", fontsize=11.5,
            fontweight="semibold", color=P.INK)
    ax.plot([], [], color=P.SLOTS[0], lw=2, label="core code-mixed → Sylheti")
    ax.plot([], [], color=P.SLOTS[1], lw=1.3, label="counterfactual partner (clean source)")
    ax.plot([], [], color=P.NEUTRAL, lw=1.3, label="other (English source, extra code-mixed directions)")
    ax.legend(loc="lower center", ncol=3, fontsize=7.8, bbox_to_anchor=(0.5, -0.05))
    P.save(fig, OUT / "direction_graph.png")


def runs():
    out = []
    for d in sorted(OUT.glob("*__*")):
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            log = [json.loads(l) for l in open(d / "train_log.jsonl", encoding="utf-8")]
            out.append((d.name, s, log))
    return out


def training_curves_all(rs):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
    for name, s, log in rs:
        k = name.split("__")[0]
        col = P.MODEL_COLORS.get(k, P.NEUTRAL)
        tr = [r for r in log if r["kind"] == "train"]
        ev = [r for r in log if r["kind"] == "eval"]
        axes[0].plot([r["step"] for r in tr], [r["loss"] for r in tr], color=col, lw=1.4, label=s["display"])
        axes[1].plot([r["step"] for r in ev], [r["dev_chrf_mean"] for r in ev], color=col, marker=P.MODEL_MARKERS[k],
                     ms=5, lw=2, label=s["display"], markeredgecolor=P.SURFACE)
        b = max(ev, key=lambda r: r["dev_chrf_mean"])
        axes[1].text(b["step"], b["dev_chrf_mean"] + 0.8, f"{b['dev_chrf_mean']:.1f}", fontsize=8, color=P.INK,
                     ha="center")
    axes[0].set_title("Training loss (EMA)", pad=8)
    axes[0].set_xlabel("optimizer step")
    axes[0].set_yscale("log")
    axes[1].set_title("Dev chrF++ (mean of monitored directions)", pad=8)
    axes[1].set_xlabel("optimizer step")
    axes[1].legend()
    fig.suptitle("Training dynamics of the three backbones", x=0.01, ha="left", y=1.05, fontsize=12.5,
                 fontweight="semibold", color=P.INK)
    fig.text(0.01, 0.99, "dev = 60 dev sentences × 4 directions, greedy decoding; best checkpoint by dev chrF++ is "
                         "kept", fontsize=9, color=P.INK2)
    P.save(fig, OUT / "training_curves_all.png")


def comparison(rs):
    rows = []
    for name, s, log in rs:
        rows.append(dict(model=s["display"], run=s["run"], hf_id=s["hf_id"], kind=C.MODELS[s["model"]]["kind"],
                         directions=len(s["directions"]), trainable_M=s["trainable_params"] / 1e6,
                         total_M=s["total_params"] / 1e6, steps=s["steps"],
                         effective_batch=s["batch_size"] * s["grad_accum"],
                         passes_over_pairs=s["epochs_over_pairs"], best_step=s["best_step"],
                         best_dev_chrf=s["best_dev_chrf"], train_min=s["train_minutes"],
                         peak_gpu_gib=s["peak_gpu_gib"]))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "model_comparison.csv", index=False)
    (OUT / "model_comparison.md").write_text(t.to_markdown(index=False, floatfmt=".2f") + "\n", encoding="utf-8")
    if len(t):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.0))
        cols = [P.MODEL_COLORS[r.split("__")[0]] for r, _, _ in rs]
        for ax, c, lab in zip(axes, ["trainable_M", "train_min", "best_dev_chrf"],
                              ["trainable parameters (M)", "training time (min, RTX 3050 4 GB)", "best dev chrF++"]):
            ax.barh(t.model, t[c], color=cols, height=0.55)
            for i, v in enumerate(t[c]):
                ax.text(v, i, f" {v:.1f}", va="center", fontsize=8, color=P.INK)
            ax.set_title(lab, fontsize=10, pad=8)
            ax.grid(axis="x")
            ax.grid(axis="y", visible=False)
            ax.invert_yaxis()
            if c != "trainable_M":
                ax.set_yticks(range(len(t)), [""] * len(t))
        fig.suptitle("Backbone comparison", x=0.01, ha="left", y=1.06, fontsize=12.5, fontweight="semibold",
                     color=P.INK)
        P.save(fig, OUT / "model_comparison.png")
    print(t.round(2).to_string(index=False))


def main():
    pipeline_diagram()
    direction_graph()
    rs = [r for r in runs() if "smoke" not in r[0]]
    if rs:
        training_curves_all(rs)
        comparison(rs)
    print("->", OUT)


if __name__ == "__main__":
    main()
