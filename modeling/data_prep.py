"""Data curation for SylMix-9: load -> clean -> validate/repair -> features -> split.

Outputs
  data/processed/sylmix9_processed.csv     one row per (tier, sentence) with all 9 views,
                                           mixing features, quality flags and split
  data/processed/data_quality_log.csv      every repair / exclusion with its reason
  data/processed/data_quality_summary.json
  modeling/reports/data/*.png              dataset statistic figures

Usage:  python modeling/data_prep.py [--audit]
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

V = C.VIEW_COLS


# ============================================================================ load
def load_raw() -> pd.DataFrame:
    frames = []
    for tier, sheet in enumerate(C.SHEETS, start=1):
        df = pd.read_excel(C.DATA_XLSX, sheet_name=sheet)
        assert df.shape[1] == 9, (sheet, df.shape)
        df.columns = V
        df.insert(0, "tier", tier)
        df.insert(1, "sheet_row", np.arange(len(df)) + 2)  # Excel row number (header = row 1)
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    d.insert(0, "uid", [f"T{t}-{r:04d}" for t, r in zip(d.tier, d.sheet_row)])
    return d


# ============================================================================ clean + repair
def clean_and_repair(d: pd.DataFrame, log: list) -> pd.DataFrame:
    raw = d.copy()
    for c in V:
        d[c] = d[c].map(T.normalize)
    n_ws = int(sum((raw[c].astype(str) != d[c]) & raw[c].notna() for c in V).sum())
    log.append(dict(uid="*", check="whitespace/unicode normalisation", action="normalised",
                    detail=f"{n_ws} cells changed (NFC, invisible chars, line breaks, double spaces)"))

    # empty cells
    for c in V:
        for uid in d.loc[d[c] == "", "uid"]:
            log.append(dict(uid=uid, check=f"empty {c}", action="exclude", detail=""))

    # C3 <-> C4 swap: C3 must be Latin, C4 must contain Bangla script
    m = d.C3.map(T.has_bangla) & ~d.C4.map(T.has_bangla)
    for uid in d.loc[m, "uid"]:
        log.append(dict(uid=uid, check="C3/C4 swapped", action="repaired (swap)", detail=""))
    d.loc[m, ["C3", "C4"]] = d.loc[m, ["C4", "C3"]].values

    # C7 <-> C9 swap: C7 should contain Bangla script, C9 should be Latin
    m = ~d.C7.map(T.has_bangla) & d.C9.map(T.has_bangla)
    for uid in d.loc[m, "uid"]:
        log.append(dict(uid=uid, check="C7/C9 swapped", action="repaired (swap)", detail=""))
    d.loc[m, ["C7", "C9"]] = d.loc[m, ["C9", "C7"]].values

    # C6 <-> C8 swap (defensive)
    m = ~d.C6.map(T.has_bangla) & d.C8.map(T.has_bangla)
    for uid in d.loc[m, "uid"]:
        log.append(dict(uid=uid, check="C6/C8 swapped", action="repaired (swap)", detail=""))
    d.loc[m, ["C6", "C8"]] = d.loc[m, ["C8", "C6"]].values
    return d


# ============================================================================ alignment audit
def _content_recall(mixed: str, clean: str, mixed_en_flags) -> float:
    """Share of the non-English words of a code-mixed view found in its clean view
    (NaN when fewer than 3 non-English words: too short to judge)."""
    mw = T.words(mixed)
    keep = [w for w, f in zip(mw, mixed_en_flags) if not f]
    if len(keep) < 3:
        return float("nan")
    cb = T.bag(T.words(clean))
    return T.overlap(T.bag(keep), cb) / len(keep)


def alignment_scores(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    en4 = d.C4.map(T.english_tokens_mixed_script)
    en7 = d.C7.map(T.english_tokens_mixed_script)
    out["rec_C4_C1"] = [_content_recall(m, c, [T.has_latin(w) for w in T.words(m)]) for m, c in zip(d.C4, d.C1)]
    out["rec_C7_C6"] = [_content_recall(m, c, [T.has_latin(w) for w in T.words(m)]) for m, c in zip(d.C7, d.C6)]
    out["rec_C3_C2"] = [_content_recall(m, c, T.match_english_in_latin(m, e)) for m, c, e in zip(d.C3, d.C2, en4)]
    out["rec_C9_C8"] = [_content_recall(m, c, T.match_english_in_latin(m, e)) for m, c, e in zip(d.C9, d.C8, en7)]
    out["chrf_C1_C6"] = [T.chrf_pair(a, b) for a, b in zip(d.C6, d.C1)]
    out["chrf_C2_C8"] = [T.chrf_pair(a.lower(), b.lower()) for a, b in zip(d.C8, d.C2)]
    return out


LABSE_PAIRS = [("C1", "C4"), ("C1", "C5"), ("C1", "C6"), ("C6", "C7")]


def labse_scores(d: pd.DataFrame) -> pd.DataFrame:
    """Cross-lingual semantic similarity (LaBSE cosine) between views that must share meaning.
    Robust to dialect rewriting, unlike surface overlap. (Not used for romanised Sylheti:
    LaBSE does not model it well.)"""
    out = pd.DataFrame(index=d.index)
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        m = SentenceTransformer("sentence-transformers/LaBSE", device="cuda" if torch.cuda.is_available() else "cpu")
        cols = sorted({c for p in LABSE_PAIRS for c in p})
        E = {c: m.encode(d[c].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
             for c in cols}
        for a, b in LABSE_PAIRS:
            out[f"labse_{a}_{b}"] = (E[a] * E[b]).sum(1)
        del m
    except Exception as exc:  # pragma: no cover
        print("LaBSE unavailable, skipping semantic alignment checks:", exc)
    return out


ALLOWED_NON_ASCII = set("।॥‘’“”…–—")


def foreign_chars(s: str) -> str:
    """Characters that are neither Bangla, ASCII nor common punctuation (other scripts,
    legacy-font debris such as † ± ǔ)."""
    return "".join(sorted({ch for ch in s if not (T.is_bangla_char(ch) or ch.isascii() or ch.isspace()
                                                  or ch in ALLOWED_NON_ASCII)}))


# Exclusion thresholds, chosen from the --audit distributions:
# * LaBSE < 0.30 isolates a block of ~100 tier-5 rows whose Sylheti columns belong to other
#   sentences, while correct heavy dialect rewrites score >= 0.35;
# * token recall < 0.25 (with >= 3 non-English words) flags code-mixed Sylheti views that do
#   not match their clean counterpart.
THRESH = dict(labse_C1_C4=0.30, labse_C1_C5=0.35, labse_C1_C6=0.30, labse_C6_C7=0.30,
              rec_C7_C6=0.25, rec_C9_C8=0.25)


# ============================================================================ features
_POS_CACHE: dict = {}


def english_pos(spans):
    """Approximate universal POS of English words, tagged within their contiguous span."""
    try:
        import nltk
        tags = []
        for span in spans:
            key = tuple(span)
            if key not in _POS_CACHE:
                _POS_CACHE[key] = [t for _, t in nltk.pos_tag(list(span), tagset="universal")]
            tags.extend(_POS_CACHE[key])
        return tags
    except Exception:
        return ["X"] * sum(len(s) for s in spans)


def ensure_nltk():
    try:
        import nltk
        for pkg in ["averaged_perceptron_tagger_eng", "universal_tagset", "averaged_perceptron_tagger"]:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
    except Exception:
        pass


def features(d: pd.DataFrame) -> pd.DataFrame:
    from rapidfuzz import fuzz
    rows = []
    for r in d.itertuples():
        w4 = T.words(r.C4)
        f4 = [T.has_latin(w) for w in w4]
        prof = T.mixing_profile(f4)
        en = [T.latin_part(w) for w, f in zip(w4, f4) if f]
        # contiguous English spans in C4 for POS tagging
        spans, cur = [], []
        for w, f in zip(w4, f4):
            if f:
                cur.append(T.latin_part(w))
            elif cur:
                spans.append(cur)
                cur = []
        if cur:
            spans.append(cur)
        pos = english_pos(spans)
        c2 = [w.lower() for w in T.words(r.C2)]
        loan = [any(fuzz.ratio(e, t) >= 80 for t in c2) for e in en]
        # Latin-script view consistency (C3 realises the same English words)
        f3 = T.match_english_in_latin(r.C3, en)
        w7 = T.words(r.C7)
        en7 = [T.latin_part(w) for w in w7 if T.has_latin(w)]
        f9 = T.match_english_in_latin(r.C9, en7)
        rows.append(dict(
            uid=r.uid,
            n_words_C1=len(T.words(r.C1)), n_words=prof["n_words"], n_en=prof["n_en"],
            en_ratio=prof["en_ratio"], n_switch=prof["n_switch"], n_spans=prof["n_spans"],
            max_span=prof["max_span"], cmi=prof["cmi"], first_en_pos=prof["first_pos"],
            n_en_C3=int(sum(f3)), en_ratio_C3=(sum(f3) / len(f3)) if f3 else 0.0,
            n_en_C7=len(en7), n_en_C9=int(sum(f9)),
            en_tokens=json.dumps(en), en_tokens_C7=json.dumps(en7), en_pos=json.dumps(pos),
            n_loan=int(sum(loan)), loan_flags=json.dumps(loan),
            n_chars_C1=len(r.C1), n_bytes_C6=len(r.C6.encode("utf-8")),
        ))
    f = pd.DataFrame(rows)
    f["ratio_bin"] = f.en_ratio.map(C.ratio_bin)
    f["ratio_bin_C3"] = f.en_ratio_C3.map(C.ratio_bin)
    return f


# ============================================================================ split
def make_split(d: pd.DataFrame) -> pd.Series:
    from sklearn.model_selection import StratifiedGroupKFold
    group = d.C1.map(lambda s: " ".join(T.words(s)).lower())
    strata = d.tier.astype(str) + "_" + d.ratio_bin.map(C.RATIO_LABELS.index).astype(str)
    # merge rare strata (fewer than 10 rows) into their tier-level stratum
    counts = strata.value_counts()
    strata = strata.where(strata.map(counts) >= 10, d.tier.astype(str) + "_rare")
    split = pd.Series("train", index=d.index)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    _, test_idx = next(sgkf.split(d, strata, groups=group))
    split.iloc[test_idx] = "test"
    rest = np.where(split.values == "train")[0]
    sgkf2 = StratifiedGroupKFold(n_splits=16, shuffle=True, random_state=C.SEED)
    _, dev_rel = next(sgkf2.split(d.iloc[rest], strata.iloc[rest], groups=group.iloc[rest]))
    split.iloc[rest[dev_rel]] = "dev"
    return split, group


# ============================================================================ figures
def figures(d: pd.DataFrame, qlog: pd.DataFrame, out: Path):
    from modeling import plotstyle as P
    import matplotlib.pyplot as plt
    P.apply()
    k = d[d.split != "excluded"]

    # 1. tier x ratio-bin cross-tab
    ct = pd.crosstab(k.tier, k.ratio_bin).reindex(columns=C.RATIO_LABELS, fill_value=0)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.grid(False)
    im = ax.imshow(ct.values, cmap=P.SEQ_CMAP, aspect="auto")
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if v > ct.values.max() * 0.55 else P.INK)
    ax.set_xticks(range(ct.shape[1]), ct.columns)
    ax.set_yticks(range(ct.shape[0]), [f"{t} word{'s' if t > 1 else ''}" for t in ct.index])
    ax.set_xlabel("English-token ratio bin (code-mixed source, C4)")
    ax.set_title("Word-count tier × ratio-bin cell sizes", pad=16)
    P.subtitle(ax, f"n = {len(k):,} curated sentences; count and ratio are coupled through length")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    P.save(fig, out / "data_tier_ratio_crosstab.png")

    # 2. ratio distribution per tier
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for t in C.TIERS:
        v = k.loc[k.tier == t, "en_ratio"].values * 100
        jitter = np.random.default_rng(t).uniform(-0.18, 0.18, len(v))
        ax.scatter(t + jitter, v, s=5, color=P.TIER_COLORS[t - 1], alpha=0.35, linewidths=0)
        ax.plot([t - 0.28, t + 0.28], [np.median(v)] * 2, color=P.INK, lw=2)
    for lo, hi, lab in C.RATIO_BINS[:-1]:
        ax.axhline(hi * 100, color=P.AXIS, lw=0.8)
    for lo, hi, lab in C.RATIO_BINS:
        ax.text(5.55, (lo + min(hi, 1.0)) / 2 * 100 if hi < 1 else 80, lab, fontsize=8, color=P.INK2, va="center")
    ax.set_xticks(C.TIERS, [f"{t}" for t in C.TIERS])
    ax.set_xlim(0.5, 6.1)
    ax.set_xlabel("English words inserted (tier)")
    ax.set_ylabel("English-token ratio (%)")
    ax.set_title("Mixing ratio by word-count tier", pad=16)
    P.subtitle(ax, "each dot one sentence; black bar = median; horizontal rules = ratio-bin edges")
    P.save(fig, out / "data_ratio_by_tier.png")

    # 3. sentence length by tier
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    data = [k.loc[k.tier == t, "n_words"].values for t in C.TIERS]
    bp = ax.boxplot(data, positions=C.TIERS, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=P.INK, lw=1.6), whiskerprops=dict(color=P.INK2, lw=0.8),
                    capprops=dict(color=P.INK2, lw=0.8), boxprops=dict(lw=0))
    for patch, col in zip(bp["boxes"], P.TIER_COLORS):
        patch.set_facecolor(col)
    ax.set_xlabel("English words inserted (tier)")
    ax.set_ylabel("Words per sentence (C4)")
    ax.set_title("Sentence length by tier", pad=16)
    P.subtitle(ax, "boxes = IQR, whiskers = 1.5 IQR; outliers hidden")
    P.save(fig, out / "data_length_by_tier.png")

    # 4. POS of English insertions per tier (100% stacked, <= 5 classes + other)
    pos_rows = []
    for r in k.itertuples():
        for p in json.loads(r.en_pos):
            pos_rows.append((r.tier, p))
    pdf = pd.DataFrame(pos_rows, columns=["tier", "pos"])
    keep = ["NOUN", "ADJ", "VERB", "ADV"]
    pdf["pos"] = pdf.pos.where(pdf.pos.isin(keep), "Other")
    share = pd.crosstab(pdf.tier, pdf.pos, normalize="index").reindex(columns=keep + ["Other"], fill_value=0) * 100
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    left = np.zeros(len(share))
    cols = P.SLOTS[:4] + [P.NEUTRAL]
    for c, col in zip(share.columns, cols):
        ax.barh(share.index, share[c], left=left, color=col, height=0.62, edgecolor=P.SURFACE, linewidth=2,
                label=c.title() if c != "Other" else "Other")
        for i, (l, v) in enumerate(zip(left, share[c])):
            if v >= 7:
                ax.text(l + v / 2, share.index[i], f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="#0b0b0b" if col in (P.SLOTS[3],) else "#ffffff")
        left += share[c].values
    ax.set_yticks(C.TIERS, [f"{t} word{'s' if t > 1 else ''}" for t in C.TIERS])
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of English tokens (%)")
    ax.set_title("Part of speech of inserted English words", pad=16)
    P.subtitle(ax, "approximate universal POS (NLTK perceptron tagger within each English span)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    P.save(fig, out / "data_english_pos_by_tier.png")

    # 5. dialect distance by tier
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    data = [k.loc[k.tier == t, "dialect_distance"].values * 100 for t in C.TIERS]
    bp = ax.boxplot(data, positions=C.TIERS, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=P.INK, lw=1.6), whiskerprops=dict(color=P.INK2, lw=0.8),
                    capprops=dict(color=P.INK2, lw=0.8), boxprops=dict(lw=0))
    for patch, col in zip(bp["boxes"], P.TIER_COLORS):
        patch.set_facecolor(col)
    ax.set_xlabel("English words inserted (tier)")
    ax.set_ylabel("Dialect distance, 100 − chrF(C1, C6)")
    ax.set_title("How far Sylheti is from Standard Bangla, per tier", pad=16)
    P.subtitle(ax, "higher = more Sylheti-specific rewriting required")
    P.save(fig, out / "data_dialect_distance_by_tier.png")

    # 6. view-to-view similarity (copy-baseline matrix) on curated data
    mat = np.zeros((9, 9))
    sample = k.sample(min(600, len(k)), random_state=C.SEED)
    for i, a in enumerate(V):
        for j, b in enumerate(V):
            mat[i, j] = 100 if i == j else np.mean([T.chrf_pair(x, y) for x, y in zip(sample[a], sample[b])])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.grid(False)
    im = ax.imshow(mat, cmap=P.SEQ_CMAP, vmin=0, vmax=100)
    for i in range(9):
        for j in range(9):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if mat[i, j] > 55 else P.INK)
    labs = [f"{c} {C.VIEWS[c]['short']}" for c in V]
    ax.set_xticks(range(9), labs, fontsize=7.5, rotation=40, ha="right")
    ax.set_yticks(range(9), labs, fontsize=7.5)
    ax.set_xlabel("reference view")
    ax.set_ylabel("hypothesis = copied view")
    ax.set_title("Copy-baseline chrF between the nine views", pad=16)
    P.subtitle(ax, f"mean sentence chrF on {len(sample)} random curated sentences")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).outline.set_visible(False)
    P.save(fig, out / "data_view_similarity.png")

    # 7. curation summary
    qa = qlog[qlog.uid != "*"].groupby(["check", "action"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(qa) + 1.2))
    cols = [P.SLOTS[0] if a.startswith("repaired") else P.NEUTRAL for a in qa.action]
    ax.barh(range(len(qa)), qa.n, color=cols, height=0.6)
    for i, n in enumerate(qa.n):
        ax.text(n + max(qa.n) * 0.01, i, str(n), va="center", fontsize=8, color=P.INK)
    ax.set_yticks(range(len(qa)), [f"{c}  [{a}]" for c, a in zip(qa.check, qa.action)], fontsize=8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("rows")
    ax.set_title("Data-curation actions", pad=16)
    n_ex = int((d.split == "excluded").sum())
    P.subtitle(ax, f"blue = repaired and kept; gray = excluded. Checks overlap: {n_ex} unique rows excluded "
                   f"of {len(d):,}")
    P.save(fig, out / "data_curation_actions.png")


# ============================================================================ main
def main(audit: bool = False):
    ensure_nltk()
    log: list = []
    d = load_raw()
    n_raw = len(d)
    d = clean_and_repair(d, log)

    a = pd.concat([alignment_scores(d), labse_scores(d)], axis=1)
    d = pd.concat([d, a], axis=1)

    if audit:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 70)
        for col in a.columns:
            s = d[col]
            print(f"\n==== {col}: quantiles", s.quantile([0, .005, .01, .02, .05, .5]).round(3).to_dict())
            print(d.loc[s.sort_values().index[:8], ["uid", col, "C1", "C4", "C5", "C6", "C7", "C8", "C9"]].to_string())
        return

    # exclusion flags
    excl = pd.Series("", index=d.index)
    for col, th in THRESH.items():
        m = d[col] < th
        for i in d.index[m]:
            log.append(dict(uid=d.uid[i], check=f"misaligned ({col} < {th})", action="exclude",
                            detail=f"{d[col][i]:.2f}"))
        excl[m] = excl[m] + col + ";"
    for c in V:
        excl[d[c] == ""] = excl[d[c] == ""] + f"empty_{c};"
    for c in ["C1", "C4", "C6", "C7"]:
        fc = d[c].map(foreign_chars)
        for i in d.index[fc != ""]:
            log.append(dict(uid=d.uid[i], check=f"foreign-script / garbled chars in {c}", action="exclude",
                            detail=fc[i]))
        excl[fc != ""] = excl[fc != ""] + f"garbled_{c};"
    no_en = ~d.C4.map(T.has_latin)
    for uid in d.uid[no_en]:
        log.append(dict(uid=uid, check="no English word in C4", action="exclude", detail=""))
    excl[no_en] = excl[no_en] + "no_english_C4;"
    no_en7 = ~d.C7.map(T.has_latin)
    for uid in d.uid[no_en7]:
        log.append(dict(uid=uid, check="no English word in C7", action="exclude", detail=""))
    excl[no_en7] = excl[no_en7] + "no_english_C7;"

    # exact duplicate rows within the same tier
    key = d.tier.astype(str) + "|" + d.C1 + "|" + d.C4
    dup = key.duplicated(keep="first")
    for uid in d.uid[dup]:
        log.append(dict(uid=uid, check="exact duplicate within tier", action="exclude", detail=""))
    excl[dup] = excl[dup] + "duplicate;"
    d["exclusion"] = excl

    f = features(d)
    d = d.merge(f, on="uid")
    d["dialect_distance"] = 1 - d.chrf_C1_C6 / 100

    keep = d.exclusion == ""
    split, group = make_split(d[keep].reset_index(drop=True))
    d["split"] = "excluded"
    d.loc[keep, "split"] = split.values
    d["group_id"] = ""
    d.loc[keep, "group_id"] = pd.factorize(group)[0]
    # base sentences that occur in several tiers (natural dose-response pairs)
    gsize = d[keep].groupby("group_id").tier.nunique()
    d["multi_tier_group"] = d.group_id.map(lambda g: bool(g != "" and gsize.get(g, 1) > 1))

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(C.PROCESSED_CSV, index=False, encoding="utf-8")
    qlog = pd.DataFrame(log)
    qlog.to_csv(C.PROCESSED_DIR / "data_quality_log.csv", index=False, encoding="utf-8")

    k = d[keep]
    summary = dict(
        raw_rows=n_raw, curated_rows=int(keep.sum()), excluded_rows=int((~keep).sum()),
        repairs={c: int(n) for c, n in Counter(x["check"] for x in log if x["action"].startswith("repaired")).items()},
        exclusions={c: int(n) for c, n in Counter(x["check"] for x in log if x["action"] == "exclude").items()},
        split_sizes=d.split.value_counts().to_dict(),
        split_by_tier=pd.crosstab(d.tier, d.split).to_dict(),
        tier_vs_measured_count_agreement=float((k.n_en == k.tier).mean()),
        measured_en_by_tier=k.groupby("tier").n_en.mean().round(3).to_dict(),
        c3_realises_c4_english=float((k.n_en_C3 >= k.n_en).mean()),
        ratio_bin_counts=k.ratio_bin.value_counts().reindex(C.RATIO_LABELS).fillna(0).astype(int).to_dict(),
        tier_ratio_crosstab=pd.crosstab(k.tier, k.ratio_bin).reindex(columns=C.RATIO_LABELS, fill_value=0).to_dict(),
        multi_tier_sentences=int(k.multi_tier_group.sum()),
        loanword_share=float(k.n_loan.sum() / max(1, k.n_en.sum())),
        thresholds=THRESH,
    )
    (C.PROCESSED_DIR / "data_quality_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                              encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    figures(d, qlog, C.MODELING_REPORTS / "data")
    print("figures ->", C.MODELING_REPORTS / "data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="print alignment-score distributions and worst rows")
    ap.add_argument("--figures_only", action="store_true", help="re-draw figures from the processed CSV")
    a = ap.parse_args()
    if a.figures_only:
        figures(pd.read_csv(C.PROCESSED_CSV), pd.read_csv(C.PROCESSED_DIR / "data_quality_log.csv"),
                C.MODELING_REPORTS / "data")
    else:
        main(audit=a.audit)
