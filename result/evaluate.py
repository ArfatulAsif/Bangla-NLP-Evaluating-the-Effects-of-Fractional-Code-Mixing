"""Sentence-level evaluation of every prediction file.

Metrics (per sentence, then aggregated in result/analysis.py)
  chrf       chrF++ (sacreBLEU, word_order=2)                          primary metric
  bleu       sentence BLEU (sacreBLEU, 13a, effective order)
  semsim     LaBSE cosine(hypothesis, reference) x 100                   exploratory semantic metric
  len_ratio  hypothesis words / reference words
  script_ok  share of letters in the script expected for the target view
  -- English handling --
  uer        untranslated-English rate: source English words left in a C6/C8 output that the
             reference does not contain (only for code-mixed sources C3/C4)
  etr        English-retention rate: reference English words reproduced in a C7/C9 output
  -- dialect fidelity (C6 / C8 targets) --
  dmr        dialect-marker recall: share of Sylheti-specific reference words (in C6 but not in C1;
             C8 vs C2 for romanised) that the output contains
  sbl        Standard-Bangla leakage: share of standard-only words (in C1 but not C6) that appear in
             the output, restricted to words visible in BOTH the clean and the code-mixed source so
             that clean vs mixed inputs are compared fairly
  -- token-level decomposition (C6 / C8 targets) --
  slot_rec   recall of the Sylheti words whose position English occupies in the code-mixed
             reference (C7 / C9)  -> the *direct* target of an English insertion
  ctx_rec    recall of the remaining (shared) Sylheti words              -> *spillover* region

Usage: python result/evaluate.py [--models nllb600m__multiview banglat5__multiview ...] [--no_semsim]
Output: result/metrics/<model>__<run>.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling import textutils as T  # noqa: E402

from sacrebleu.metrics import BLEU, CHRF  # noqa: E402

CHRFPP = CHRF(word_order=2)
SBLEU = BLEU(effective_order=True)


# ----------------------------------------------------------------------------- reference-side features
def reference_features(proc: pd.DataFrame) -> dict:
    """Per (uid, target view): dialect markers, standard forms, slots, context, English lists."""
    feats = {}
    for r in proc.itertuples():
        en_src = json.loads(r.en_tokens)
        en7 = json.loads(r.en_tokens_C7)
        for tgt in ["C6", "C7", "C8", "C9"]:
            ref_w = T.words(getattr(r, tgt))
            d = dict(en_src=en_src)
            if tgt in ("C6", "C8"):
                std_view, mix_src = ("C1", "C4") if tgt == "C6" else ("C2", "C3")
                mixed_ref = r.C7 if tgt == "C6" else r.C9
                ref_b, std_b = T.bag(ref_w), T.bag(T.words(getattr(r, std_view)))
                markers = ref_b - std_b
                std_only = std_b - ref_b
                visible_mixed = T.bag(T.words(getattr(r, mix_src)))
                std_shared = std_only & visible_mixed
                mw = T.words(mixed_ref)
                flags = ([T.has_latin(w) for w in mw] if tgt == "C6"
                         else T.match_english_in_latin(mixed_ref, en7))
                slot_idx, ctx_idx = T.align_slots(mw, ref_w, flags)
                slot_b = T.bag([ref_w[i] for i in slot_idx])
                ctx_b = T.bag([ref_w[i] for i in ctx_idx])
                d.update(markers=markers, markers_ctx=markers - slot_b, std_shared=std_shared,
                         slot=slot_b, ctx=ctx_b)
            else:
                d["en_ref"] = (T.english_tokens_mixed_script(getattr(r, tgt)) if tgt == "C7"
                               else [w for w, f in zip(ref_w, T.match_english_in_latin(getattr(r, tgt), en7)) if f])
            feats[(r.uid, tgt)] = d
    return feats


def _frac(num, den):
    return num / den if den else np.nan


def _english_present(words_lower, e):
    return any(w == e or w.startswith(e) for w in words_lower)


def sentence_metrics(row, F) -> dict:
    hyp, ref = str(row.hypothesis) if isinstance(row.hypothesis, str) else "", str(row.reference)
    hn, rn = T.normalize_eval(hyp), T.normalize_eval(ref)
    hw, rw = T.words(hyp), T.words(ref)
    hb = T.bag(hw)
    hl = [w.lower() for w in hw]
    rl = [w.lower() for w in rw]
    tgt, src = row.tgt_view, row.src_view
    f = F[(row.uid, tgt)]
    m = dict(
        chrf=CHRFPP.sentence_score(hn, [rn]).score,
        bleu=SBLEU.sentence_score(hn, [rn]).score,
        len_ratio=_frac(len(hw), len(rw)),
        exact=float(hn == rn),
    )
    bf = T.bangla_fraction(hyp)
    exp_script = C.VIEWS[tgt]["script"]
    m["script_ok"] = bf if exp_script == "Beng" else (1 - bf if exp_script == "Latn" else np.nan)
    if tgt in ("C6", "C8"):
        if src in ("C3", "C4"):
            en = [e for e in f["en_src"] if len(e) >= 2]
            left = [e for e in en if _english_present(hl, e) and not _english_present(rl, e)]
            m["uer"] = _frac(len(left), len(en))
        m["dmr"] = _frac(T.overlap(hb, f["markers"]), sum(f["markers"].values()))
        m["dmr_ctx"] = _frac(T.overlap(hb, f["markers_ctx"]), sum(f["markers_ctx"].values()))
        m["sbl"] = _frac(T.overlap(hb, f["std_shared"]), sum(f["std_shared"].values()))
        m["slot_rec"] = _frac(T.overlap(hb, f["slot"]), sum(f["slot"].values()))
        m["ctx_rec"] = _frac(T.overlap(hb, f["ctx"]), sum(f["ctx"].values()))
    else:
        en_ref = [T.latin_part(e) if tgt == "C9" else e for e in f["en_ref"]]
        en_ref = [e for e in en_ref if len(e) >= 2]
        m["etr"] = _frac(sum(_english_present(hl, e) for e in en_ref), len(en_ref))
    return m


def semsim(hyps, refs, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    hyps = [h if isinstance(h, str) and h else "." for h in hyps]
    eh = model.encode(hyps, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    er = model.encode(list(refs), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (eh * er).sum(1) * 100


def pick_device(want="auto"):
    import torch
    if want != "auto":
        return want
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 2.5 * 2 ** 30:
            return "cuda"
    return "cpu"


def evaluate_file(pred_csv: Path, proc: pd.DataFrame, F: dict, do_semsim: bool, device: str) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv, keep_default_na=False)
    rows = [sentence_metrics(r, F) for r in pred.itertuples()]
    met = pd.concat([pred, pd.DataFrame(rows)], axis=1)
    if do_semsim:
        met["semsim"] = semsim(met.hypothesis.tolist(), met.reference.tolist(), device)
    feat_cols = ["uid", "n_switch", "n_spans", "max_span", "cmi", "first_en_pos", "n_loan", "en_pos",
                 "loan_flags", "dialect_distance", "en_ratio_C3", "ratio_bin_C3", "n_en_C3", "multi_tier_group",
                 "group_id"]
    met = met.merge(proc[feat_cols], on="uid", how="left")
    return met


def corpus_scores(met: pd.DataFrame) -> pd.DataFrame:
    out = []
    for d, g in met.groupby("direction", sort=False):
        hyps = [T.normalize_eval(h) for h in g.hypothesis]
        refs = [[T.normalize_eval(r) for r in g.reference]]
        row = dict(direction=d, n=len(g), chrf_corpus=CHRFPP.corpus_score(hyps, refs).score,
                   bleu_corpus=BLEU().corpus_score(hyps, refs).score)
        for c in ["chrf", "bleu", "semsim", "uer", "etr", "dmr", "sbl", "slot_rec", "ctx_rec", "script_ok",
                  "len_ratio", "exact"]:
            if c in g:
                row[f"{c}_mean"] = g[c].mean()
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="prediction dirs under inference/outputs")
    ap.add_argument("--no_semsim", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    proc = pd.read_csv(C.PROCESSED_CSV)
    proc = proc[proc.split != "excluded"]
    F = reference_features(proc)
    dirs = args.models or sorted(p.name for p in C.PRED_DIR.iterdir() if (p / "predictions.csv").exists())
    device = pick_device(args.device)
    C.METRIC_DIR.mkdir(parents=True, exist_ok=True)
    for name in dirs:
        met = evaluate_file(C.PRED_DIR / name / "predictions.csv", proc, F, not args.no_semsim, device)
        met.to_csv(C.METRIC_DIR / f"{name}.csv", index=False, encoding="utf-8")
        cs = corpus_scores(met)
        cs.insert(0, "system", name)
        cs.to_csv(C.METRIC_DIR / f"{name}__corpus.csv", index=False)
        print(f"== {name} (semsim on {device})")
        print(cs[["direction", "n", "chrf_corpus", "bleu_corpus"] +
                 [c for c in ["semsim_mean", "uer_mean", "etr_mean", "dmr_mean", "sbl_mean"] if c in cs]
                 ].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
