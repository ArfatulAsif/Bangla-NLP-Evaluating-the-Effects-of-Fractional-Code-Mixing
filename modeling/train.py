"""Train one any-to-any multi-view model (all 14 Bangla/English -> Sylheti directions).

Usage
  python modeling/train.py --model nllb600m
  python modeling/train.py --model banglat5
  python modeling/train.py --model byt5small
  python modeling/train.py --model nllb600m --directions C3-C6 --run single_C3C6   # single-pair run
  python modeling/train.py --model nllb600m --steps 30 --run smoke                  # smoke test

Writes
  <CKPT_DIR>/<model>__<run>/best/          best checkpoint by dev chrF++ (LoRA adapter or full model)
  modeling/reports/<model>__<run>/train_log.jsonl, summary.json, training_curves.png
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling import models as M  # noqa: E402

import torch  # noqa: E402


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_pairs(df: pd.DataFrame, directions):
    pairs = []
    for r in df.itertuples():
        for s, t in directions:
            pairs.append((getattr(r, s), getattr(r, t), s, t))
    return pairs


def make_optimizer(model, spec, total_steps):
    params = [p for p in model.parameters() if p.requires_grad]
    if spec["optimizer"] == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(params, lr=spec["lr"], scale_parameter=False, relative_step=False, warmup_init=False,
                        weight_decay=spec["weight_decay"])
    else:
        opt = torch.optim.AdamW(params, lr=spec["lr"], weight_decay=spec["weight_decay"])
    warm = spec["warmup"]

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return max(0.05, 1.0 - prog)  # linear decay to 5%

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


@torch.no_grad()
def dev_loss(model, tok, name, spec, pairs, bs):
    model.eval()
    dev = M.device()
    tot, n = 0.0, 0
    for b in range(0, len(pairs), bs):
        chunk = pairs[b:b + bs]
        src = M.encode_sources(tok, name, [p[0] for p in chunk], [p[2] for p in chunk], [p[3] for p in chunk],
                               spec["max_src_len"])
        tgt = M.encode_targets(tok, name, [p[1] for p in chunk], [p[3] for p in chunk], spec["max_tgt_len"])
        batch = {k: v.to(dev) for k, v in M.collate(tok, src, tgt).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            loss = model(**batch).loss
        tot += loss.item() * len(chunk)
        n += len(chunk)
    model.train()
    return tot / max(1, n)


@torch.no_grad()
def dev_chrf(model, tok, name, dev_df, directions, n_rows=60):
    from sacrebleu.metrics import CHRF
    from modeling.textutils import normalize_eval
    model.eval()
    sub = dev_df.sample(min(n_rows, len(dev_df)), random_state=C.SEED)
    scores = {}
    for s, t in directions:
        hyps = M.generate(model, tok, name, sub[s].tolist(), s, t, batch_size=32, num_beams=1)
        refs = sub[t].tolist()
        scores[C.direction_name(s, t)] = CHRF(word_order=2).corpus_score(
            [normalize_eval(h) for h in hyps], [[normalize_eval(r) for r in refs]]).score
    model.train()
    return scores


def save_checkpoint(model, tok, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(path))
    tok.save_pretrained(str(path))


def plot_curves(log_rows, out_png, title):
    from modeling import plotstyle as P
    import matplotlib.pyplot as plt
    P.apply()
    tr = [r for r in log_rows if r["kind"] == "train"]
    ev = [r for r in log_rows if r["kind"] == "eval"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    ax = axes[0]
    ax.plot([r["step"] for r in tr], [r["loss"] for r in tr], color=P.SLOTS[0], lw=1.2, label="train (EMA)")
    if ev:
        ax.plot([r["step"] for r in ev], [r["dev_loss"] for r in ev], color=P.SLOTS[1], marker="o", ms=4,
                label="dev")
    ax.set_title("Cross-entropy loss", pad=12)
    ax.set_xlabel("step")
    ax.legend()
    ax = axes[1]
    if ev:
        dirs = list(ev[0]["dev_chrf"].keys())
        for i, dname in enumerate(dirs):
            ys = [r["dev_chrf"][dname] for r in ev]
            ax.plot([r["step"] for r in ev], ys, color=P.SLOTS[i], marker="o", ms=4, label=dname)
        ax.plot([r["step"] for r in ev], [r["dev_chrf_mean"] for r in ev], color=P.INK, lw=1.2,
                label="mean")
        best = max(ev, key=lambda r: r["dev_chrf_mean"])
        ax.axvline(best["step"], color=P.AXIS, lw=0.8)
        ax.text(best["step"], ax.get_ylim()[0], " best", color=P.INK2, fontsize=8, va="bottom")
    ax.set_title("Dev chrF++ (greedy, 60 sentences)", pad=12)
    ax.set_xlabel("step")
    ax.legend(fontsize=7.5)
    ax = axes[2]
    ax.plot([r["step"] for r in tr], [r["lr"] for r in tr], color=P.SLOTS[2], lw=1.2)
    ax.set_title("Learning rate", pad=12)
    ax.set_xlabel("step")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="semibold", color=P.INK, y=1.04)
    P.save(fig, out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--run", default="multiview")
    ap.add_argument("--directions", default="all", help="'all' or comma list like C3-C6,C4-C7")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--eval_every", type=int, default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    spec = dict(C.MODELS[args.model])
    if args.steps:
        spec["train_steps"] = args.steps
    if args.eval_every:
        spec["eval_every"] = args.eval_every
    if args.directions == "all":
        directions = C.BYT5_DIRECTIONS if args.model == "byt5small" else C.TRAIN_DIRECTIONS
    else:
        directions = [tuple(x.split("-")) for x in args.directions.split(",")]
    monitor = [d for d in C.DEV_MONITOR_DIRECTIONS if d in directions] or directions[:4]

    df = pd.read_csv(C.PROCESSED_CSV)
    train_df, dev_df = df[df.split == "train"], df[df.split == "dev"]
    pairs = build_pairs(train_df, directions)
    dev_pairs = build_pairs(dev_df, monitor)
    print(f"[{args.model}/{args.run}] train pairs={len(pairs):,} ({len(train_df)} sentences x "
          f"{len(directions)} directions); dev pairs={len(dev_pairs)}")

    model, tok = M.load_for_training(args.model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"params: trainable {n_train / 1e6:.1f}M / total {n_total / 1e6:.1f}M")
    opt, sched = make_optimizer(model, spec, spec["train_steps"])

    rep_dir = C.MODELING_REPORTS / f"{args.model}__{args.run}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    ckpt = M.checkpoint_dir(args.model, args.run)
    log_f = open(rep_dir / "train_log.jsonl", "w", encoding="utf-8")
    log_rows = []

    def log(row):
        log_rows.append(row)
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()

    dev = M.device()
    model.train()
    bs, ga = spec["batch_size"], spec["grad_accum"]

    def length_grouped_batches():
        """Shuffle, then sort inside mega-chunks of 64 batches by length -> little padding."""
        idx = list(range(len(pairs)))
        random.shuffle(idx)
        batches = []
        for m in range(0, len(idx), bs * 64):
            mega = sorted(idx[m:m + bs * 64], key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
            batches += [mega[b:b + bs] for b in range(0, len(mega), bs) if len(mega[b:b + bs]) == bs]
        random.shuffle(batches)
        return batches

    batches, cursor, epoch = length_grouped_batches(), 0, 0
    ema, best, best_step = None, -1.0, 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats() if dev.type == "cuda" else None
    for step in range(1, spec["train_steps"] + 1):
        for _ in range(ga):
            if cursor >= len(batches):
                batches, cursor, epoch = length_grouped_batches(), 0, epoch + 1
            chunk = [pairs[i] for i in batches[cursor]]
            cursor += 1
            src = M.encode_sources(tok, args.model, [p[0] for p in chunk], [p[2] for p in chunk],
                                   [p[3] for p in chunk], spec["max_src_len"])
            tgt = M.encode_targets(tok, args.model, [p[1] for p in chunk], [p[3] for p in chunk],
                                   spec["max_tgt_len"])
            batch = {k: v.to(dev) for k, v in M.collate(tok, src, tgt).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(**batch).loss / ga
            loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        lv = loss.item() * ga
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        if step % 25 == 0 or step == 1:
            log(dict(kind="train", step=step, loss=ema, lr=sched.get_last_lr()[0], epoch=epoch,
                     elapsed=time.time() - t0))
        if step % 100 == 0:
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
            rate = step / (time.time() - t0)
            print(f"step {step:5d} loss {ema:.3f} lr {sched.get_last_lr()[0]:.2e} {rate:.2f} it/s "
                  f"peak {mem:.2f} GiB eta {(spec['train_steps'] - step) / rate / 60:.1f} min", flush=True)
        if step % spec["eval_every"] == 0 or step == spec["train_steps"]:
            dl = dev_loss(model, tok, args.model, spec, dev_pairs, bs * 2)
            ch = dev_chrf(model, tok, args.model, dev_df, monitor)
            mean = float(np.mean(list(ch.values())))
            log(dict(kind="eval", step=step, dev_loss=dl, dev_chrf=ch, dev_chrf_mean=mean,
                     elapsed=time.time() - t0))
            print(f"  [eval] step {step} dev_loss {dl:.3f} dev chrF++ {mean:.2f} {ch}", flush=True)
            if mean > best:
                best, best_step = mean, step
                save_checkpoint(model, tok, ckpt)
    log_f.close()
    summary = dict(model=args.model, run=args.run, hf_id=spec["hf_id"], display=spec["display"],
                   directions=[C.direction_name(*d) for d in directions], train_sentences=len(train_df),
                   train_pairs=len(pairs), steps=spec["train_steps"], batch_size=bs, grad_accum=ga,
                   epochs_over_pairs=spec["train_steps"] * bs * ga / len(pairs),
                   trainable_params=n_train, total_params=n_total, best_dev_chrf=best, best_step=best_step,
                   train_minutes=(time.time() - t0) / 60,
                   peak_gpu_gib=(torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0),
                   checkpoint=str(ckpt), spec=spec)
    (rep_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_curves(log_rows, rep_dir / "training_curves.png", f"{spec['display']} — {args.run}")
    print(json.dumps({k: v for k, v in summary.items() if k != "spec"}, indent=2))


if __name__ == "__main__":
    main()
