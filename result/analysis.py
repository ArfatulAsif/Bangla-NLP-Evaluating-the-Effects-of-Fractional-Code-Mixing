"""All result tables and figures for the SylMix-9 study, generated from result/metrics/*.csv.

Analyses
  A  leaderboard (all 14 directions) + source x target heat maps
  B  quality by English word count (tiers 1-5, and all tiers together)
  C  quality by English-token ratio bin (1-20, 21-40, 41-60, 60%+, and all together) + continuous curve
  D  joint tier x ratio heat map
  E  count vs ratio: which predicts quality once length is controlled? (OLS, cluster-robust)
  F  counterfactual anchor-vs-noise test: same sentence with vs without English (paired Delta)
  G  direct vs spillover decomposition (slot vs context word recall) + token-type breakdown
  H  dialect fidelity (marker recall, Standard-Bangla leakage, identity collapse) vs intensity
  I  English handling (untranslated / retained English)
  J  automatic error taxonomy by tier and ratio bin
  K  metric agreement (chrF++, BLEU, LaBSE) by tier
  L  mixing-sensitivity slopes per model (robustness)
  M  matched multi-tier sentences (natural dose-response)
  N  dialect distance (C1 vs C6) as a moderator of quality and of the English effect

Usage: python result/analysis.py
Outputs: result/figures/*.png, result/tables/*.csv|.md, result/analysis_summary.json
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modeling import config as C  # noqa: E402
from modeling import plotstyle as P  # noqa: E402
from modeling import textutils as T  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
P.apply()
FIG, TAB = C.FIG_DIR, C.TABLE_DIR
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(C.SEED)
SUMMARY: dict = {}
MAIN = {"sys": None}  # set in main(): best-dev full-direction model
NBOOT = 2000
# clean counterpart of each code-mixed direction (same sentence, same target, no English)
# predictor colours (kept apart from the model slot colours)
COUNT_COL, RATIO_COL = "#84b9f3", "#0e3d7e"
# source conditions of the main model (mixed-script C4 vs romanised Banglish C3); clean partners are neutral gray
MIX_C4, MIX_C3 = "#257de0", "#0e3d7e"
CLEAN_PARTNER = {"C3->C6": "C2->C6", "C3->C8": "C2->C8", "C4->C6": "C1->C6", "C4->C8": "C1->C8"}


# ============================================================================ loading
def load():
    systems = {}
    for name in ["nllb600m__multiview", "banglat5__multiview", "byt5small__multiview", "copy__baseline"]:
        p = C.METRIC_DIR / f"{name}.csv"
        if p.exists():
            systems[name] = pd.read_csv(p, keep_default_na=False, na_values=[""])
    proc = pd.read_csv(C.PROCESSED_CSV)
    return systems, proc[proc.split == "test"]


def key(name):
    return name.split("__")[0]


def disp(name):
    k = key(name)
    return C.MODELS[k]["display"] if k in C.MODELS else "Copy baseline"


def color(name):
    return P.MODEL_COLORS[key(name)]


def marker(name):
    return P.MODEL_MARKERS[key(name)]


# ============================================================================ stats helpers
def boot_ci(x, n=NBOOT):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) == 1:
        return x[0], np.nan, np.nan
    idx = RNG.integers(0, len(x), (n, len(x)))
    bs = x[idx].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def wilcoxon_p(d):
    d = np.asarray(pd.Series(d).dropna(), dtype=float)
    d = d[d != 0]
    if len(d) < 6:
        return np.nan
    return stats.wilcoxon(d).pvalue


def holm(pvals):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def adjusted_means(y, level, tier, levels, nboot=500):
    """Tier-standardised mean of y for each level (g-computation on y ~ level + tier fixed effects).
    Answers: what would the mean be if every sentence had this level, holding the tier mix fixed?"""
    y, level, tier = np.asarray(y, float), np.asarray(level, dtype=object), np.asarray(tier)
    tiers = sorted(set(tier))

    def est(idx):
        yl, ll, tl = y[idx], level[idx], tier[idx]
        Xl = np.stack([(ll == lv).astype(float) for lv in levels], 1)
        Xt = np.stack([(tl == t_).astype(float) for t_ in tiers[1:]], 1) if len(tiers) > 1 else np.zeros((len(yl), 0))
        beta = np.linalg.lstsq(np.hstack([Xl, Xt]), yl, rcond=None)[0]
        base = (Xt @ beta[len(levels):]).mean() if Xt.shape[1] else 0.0
        out = beta[:len(levels)] + base
        out[Xl.sum(0) == 0] = np.nan
        return out

    point = est(np.arange(len(y)))
    bs = np.array([est(RNG.integers(0, len(y), len(y))) for _ in range(nboot)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return point, lo, hi


def fmt_ci(m, lo, hi, d=1):
    if np.isnan(m):
        return "–"
    if np.isnan(lo):
        return f"{m:.{d}f}"
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def to_md(df: pd.DataFrame, path: Path, floatfmt=".2f"):
    df.to_csv(path.with_suffix(".csv"), index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt)
    except Exception:
        md = df.to_string(index=False)
    # an empty cell (direction not trained, or no sentences in the cell) reads as "–", not "nan"
    md = re.sub(r"(?<=\s)nan(?=\s*\|)", "–  ", md)
    path.with_suffix(".md").write_text(md + "\n", encoding="utf-8")


def group_axis(by):
    if by == "tier":
        return C.TIERS, [str(t) for t in C.TIERS], "English words inserted (tier)"
    return C.RATIO_LABELS, C.RATIO_LABELS, "English-token ratio of the code-mixed source"


def by_group(df, by, col):
    """mean + CI per level of `by` (tier or ratio_bin) plus the pooled 'All' estimate."""
    levels, labels, _ = group_axis(by)
    rows = []
    for lv, lab in zip(levels, labels):
        g = df.loc[df[by] == lv, col].dropna()
        m, lo, hi = boot_ci(g)
        rows.append(dict(level=lab, n=len(g), mean=m, lo=lo, hi=hi))
    m, lo, hi = boot_ci(df[col])
    rows.append(dict(level="All", n=int(df[col].notna().sum()), mean=m, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def ratio_col_for(src):
    """Intensity of the *actual* source: Latin-script sources use the C3 ratio."""
    return ("ratio_bin_C3", "en_ratio_C3") if src == "C3" else ("ratio_bin", "en_ratio")


def with_bins(df):
    df = df.copy()
    lat = df.src_view == "C3"
    df["rb"] = np.where(lat, df.ratio_bin_C3, df.ratio_bin)
    df["rr"] = np.where(lat, df.en_ratio_C3, df.en_ratio)
    return df


# ============================================================================ plotting helpers
def draw_group_lines(ax, by, series, ylabel=None, zero=False, all_sep=True):
    """series: list of (label, color, marker, table from by_group)."""
    levels, labels, xlabel = group_axis(by)
    xs = list(range(len(labels)))
    x_all = len(labels) + 0.6
    k = len(series)
    for i, item in enumerate(series):
        lab, col, mk, tb = item[:4]
        st = item[4] if len(item) > 4 else {}
        off = (i - (k - 1) / 2) * 0.09
        t = tb[tb.level != "All"]
        a = tb[tb.level == "All"].iloc[0]
        mfc = st.get("mfc", col)
        mec = col if mfc == "none" else P.SURFACE
        ax.errorbar(np.array(xs) + off, t["mean"], yerr=[t["mean"] - t["lo"], t["hi"] - t["mean"]],
                    color=col, marker=mk, ms=5.5, lw=st.get("lw", 2), ls=st.get("ls", "-"), elinewidth=1,
                    capsize=0, label=lab, markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=1)
        ax.errorbar([x_all + off], [a["mean"]], yerr=[[a["mean"] - a["lo"]], [a["hi"] - a["mean"]]],
                    color=col, marker=mk, ms=6.5, elinewidth=1, capsize=0, markerfacecolor=mfc,
                    markeredgecolor=mec, markeredgewidth=1)
    if all_sep:
        ax.axvline(len(labels) - 0.2, color=P.AXIS, lw=0.8)
    if zero:
        ax.axhline(0, color=P.INK2, lw=0.9)
    ax.set_xticks(xs + [x_all], labels + ["All"])
    ax.set_xlim(-0.4, x_all + 0.4)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def fig_title(fig, title, sub=None, y=1.02):
    """Figure title + subtitle stacked above the plot area; spacing is fixed in inches so the two lines never
    collide, whatever the figure height. Call before tight_layout (fig.text is not reserved by tight_layout,
    and savefig uses bbox_inches='tight', so text above y = 1 is kept)."""
    h = fig.get_size_inches()[1]
    base = y + 0.06 / h
    if sub:
        fig.text(0.01, base, sub, ha="left", va="bottom", fontsize=9, color=P.INK2)
        base += (0.27 + 0.17 * sub.count("\n")) / h
    fig.text(0.01, base, title, ha="left", va="bottom", fontsize=12.5, fontweight="semibold", color=P.INK)


def model_systems(systems, with_copy=False):
    out = [s for s in systems if not s.startswith("copy")]
    return out + (["copy__baseline"] if with_copy and "copy__baseline" in systems else [])


# ============================================================================ A leaderboard
def analysis_A(systems):
    rows = []
    for name, df in systems.items():
        cs = pd.read_csv(C.METRIC_DIR / f"{name}__corpus.csv")
        cs["system"] = disp(name)
        cs["key"] = name
        rows.append(cs)
    lb = pd.concat(rows, ignore_index=True)
    piv = lb.pivot_table(index="direction", columns="system", values="chrf_corpus", sort=False)
    order = [C.direction_name(*d) for d in C.EVAL_DIRECTIONS]
    piv = piv.reindex(order)
    cols = [disp(s) for s in systems]
    piv = piv[[c for c in cols if c in piv.columns]]
    out = piv.reset_index()
    out.insert(1, "group", ["core" if tuple(d.split("->")) in C.CORE_DIRECTIONS else "aux" for d in out.direction])
    to_md(out, TAB / "A_leaderboard_chrf", ".1f")
    pb = lb.pivot_table(index="direction", columns="system", values="bleu_corpus", sort=False).reindex(order)
    to_md(pb[[c for c in cols if c in pb.columns]].reset_index(), TAB / "A_leaderboard_bleu", ".1f")
    full = lb[["system", "direction", "n", "chrf_corpus", "bleu_corpus", "chrf_mean"] +
              [c for c in ["semsim_mean", "uer_mean", "etr_mean", "dmr_mean", "sbl_mean"] if c in lb]]
    to_md(full, TAB / "A_leaderboard_full", ".2f")
    SUMMARY["leaderboard_chrf"] = {d: {k: round(v, 2) for k, v in r.items() if pd.notna(v)}
                                   for d, r in piv.to_dict(orient="index").items()}

    # fig01: core + counterfactual directions, dot plot per system
    show = [C.direction_name(*d) for d in C.CORE_DIRECTIONS] + ["C1->C6", "C2->C6", "C2->C8", "C5->C6"]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    sys_list = model_systems(systems, with_copy=True)
    for i, s in enumerate(sys_list):
        y = [piv.loc[d, disp(s)] if disp(s) in piv.columns and d in piv.index else np.nan for d in show]
        off = (i - (len(sys_list) - 1) / 2) * 0.16
        ax.scatter(np.arange(len(show)) + off, y, s=46, color=color(s), marker=marker(s), label=disp(s),
                   edgecolors=P.SURFACE, linewidths=1, zorder=3)
    best = [np.nanmax([piv.loc[d, disp(s)] for s in model_systems(systems) if disp(s) in piv.columns]) for d in show]
    for j, b in enumerate(best):
        ax.text(j, b + 3, f"{b:.1f}", ha="center", fontsize=8, color=P.INK)
    ax.axvline(len(C.CORE_DIRECTIONS) - 0.5, color=P.AXIS, lw=0.8)
    ax.text(0, 104, "core code-mixed → Sylheti", fontsize=8.5, color=P.INK2)
    ax.text(len(C.CORE_DIRECTIONS) - 0.3, 104, "clean / English sources", fontsize=8.5, color=P.INK2)
    ax.set_xticks(range(len(show)), [d.replace("->", "→") for d in show])
    ax.set_ylim(0, 110)
    ax.set_ylabel("corpus chrF++ (test)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig_title(fig, "Translation quality into Sylheti, per direction",
              "test set (n = 955 sentences); number = best trained model; copy baseline = source copied unchanged")
    P.save(fig, FIG / "fig01_leaderboard.png")

    # fig02: source x target heat maps (one panel per trained model)
    ms = model_systems(systems)
    fig, axes = plt.subplots(1, len(ms), figsize=(4.1 * len(ms), 3.9), squeeze=False)
    for ax, s in zip(axes[0], ms):
        M = np.full((5, 4), np.nan)
        for i, src in enumerate(["C1", "C2", "C3", "C4", "C5"]):
            for j, tgt in enumerate(["C6", "C7", "C8", "C9"]):
                d = f"{src}->{tgt}"
                if d in piv.index and disp(s) in piv.columns:
                    M[i, j] = piv.loc[d, disp(s)]
        ax.grid(False)
        ax.imshow(np.ma.masked_invalid(M), cmap=P.SEQ_CMAP, vmin=0, vmax=100)
        for i in range(5):
            for j in range(4):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9,
                            color="#ffffff" if M[i, j] > 55 else P.INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=9, color=P.NEUTRAL)
        ax.set_xticks(range(4), [f"{c}\n{C.VIEWS[c]['short']}" for c in ["C6", "C7", "C8", "C9"]], fontsize=8)
        ax.set_yticks(range(5), [f"{c} {C.VIEWS[c]['short']}" for c in ["C1", "C2", "C3", "C4", "C5"]], fontsize=8)
        ax.set_title(disp(s), fontsize=10, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig_title(fig, "Source view × Sylheti target view (corpus chrF++)",
              "– = direction not trained (clean sources are not asked to invent English); darker = better", y=1.0)
    P.save(fig, FIG / "fig02_source_target_heatmap.png")
    return piv


# ============================================================================ B/C intensity curves
def intensity_tables(systems, by):
    rows = []
    for s, df in systems.items():
        df = with_bins(df)
        for d in df.direction.unique():
            g = df[df.direction == d].copy()
            if by == "ratio_bin":
                g["ratio_bin"] = g["rb"]  # ratio of the actual source view (C3 or C4)
            tb = by_group(g, by, "chrf")
            tb.insert(0, "direction", d)
            tb.insert(0, "system", disp(s))
            tb["key"] = s
            rows.append(tb)
    return pd.concat(rows, ignore_index=True)


def trend_test(systems, by):
    """Spearman rho between intensity level and sentence chrF++ (Holm-corrected across tests)."""
    rows = []
    for s, df in systems.items():
        df = with_bins(df)
        for d in df.direction.unique():
            g = df[df.direction == d]
            x = g.tier if by == "tier" else g.rb.map(C.RATIO_LABELS.index)
            rho, p = stats.spearmanr(x, g.chrf)
            rows.append(dict(system=disp(s), direction=d, rho=rho, p=p))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    return t


def fig_intensity(systems, tab, by, fname, title, sub):
    dirs = [C.direction_name(*d) for d in C.CORE_DIRECTIONS]
    fig, axes = plt.subplots(1, len(dirs), figsize=(3.3 * len(dirs), 3.6), sharey=False)
    for ax, d in zip(axes, dirs):
        series = []
        for s in model_systems(systems, with_copy=True):
            tb = tab[(tab.key == s) & (tab.direction == d)]
            if s.startswith("copy") and len(tb) and tb[tb.level == "All"]["mean"].iloc[0] < 5:
                # above the plot area, right-aligned (the panel title is left-aligned), so it never meets data
                ax.text(1.0, 1.015, "copy baseline ≈ 0, not shown (script differs)", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=7.5, color=P.INK2)
                continue  # cross-script copy scores ~0 and would only flatten the panel
            if len(tb):
                series.append((disp(s), color(s), marker(s), tb))
        partner = CLEAN_PARTNER.get(d)
        main = MAIN["sys"]
        if partner:
            m_ = with_bins(systems[main])
            mixed_rows = m_[m_.direction == d].set_index("uid")
            cl = m_[m_.direction == partner].copy()
            cl[by] = cl.uid.map(mixed_rows["tier" if by == "tier" else "rb"])
            series.append((f"clean source, same sentences ({disp(main).split(' ')[0]})", P.INK2, "o",
                           by_group(cl, by, "chrf"), dict(ls="--", mfc="none", lw=1.4)))
        draw_group_lines(ax, by, series, ylabel="mean sentence chrF++" if d == dirs[0] else None)
        if partner:
            ax.text(0.02, 0.97, f"dashed = {partner.replace('->', ' → ')}", transform=ax.transAxes, fontsize=7.5,
                    color=P.INK2, va="top")
        ax.set_title(d.replace("->", " → "), fontsize=10.5, pad=8)
        ax.tick_params(axis="x", labelsize=7.5 if by != "tier" else 8.5)
        if by != "tier":
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    hl = {}
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    fig.legend(list(hl.values()), list(hl.keys()), ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig_title(fig, title, sub, y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / fname)


def analysis_BC(systems):
    for by, tag in [("tier", "B_wordcount"), ("ratio_bin", "C_ratio")]:
        tab = intensity_tables(systems, by)
        tab["ci"] = [fmt_ci(m, lo, hi) for m, lo, hi in zip(tab["mean"], tab.lo, tab.hi)]
        wide = tab.pivot_table(index=["direction", "system"], columns="level", values="ci", aggfunc="first",
                               sort=False)
        levels = [str(x) for x in (C.TIERS if by == "tier" else C.RATIO_LABELS)] + ["All"]
        wide = wide[[c for c in levels if c in wide.columns]].reset_index()
        to_md(wide, TAB / f"{tag}_chrf_by_level")
        # compact: main model, every direction, means only (CIs are in the full table)
        mm = tab[tab.key == MAIN["sys"]].pivot_table(index="direction", columns="level", values="mean", sort=False)
        order = [C.direction_name(*d) for d in C.EVAL_DIRECTIONS]
        mm = mm.reindex([d for d in order if d in mm.index])[[c for c in levels if c in mm.columns]]
        to_md(mm.reset_index(), TAB / f"{tag}_main_model", ".1f")
        nt = tab[tab.system == tab.system.iloc[0]].drop_duplicates(["direction", "level"])
        to_md(nt.pivot_table(index="direction", columns="level", values="n", sort=False)[levels].reset_index(),
              TAB / f"{tag}_cell_sizes", ".0f")
        tt = trend_test(systems, by)
        to_md(tt, TAB / f"{tag}_trend_test", ".4f")
        SUMMARY[f"{tag}_trend"] = tt.round(4).to_dict(orient="records")
        SUMMARY[f"{tag}_table"] = tab[["system", "direction", "level", "n", "mean", "lo", "hi"]].round(2).to_dict(
            orient="records")
        if by == "tier":
            fig_intensity(systems, tab, by, "fig03_quality_by_wordcount.png",
                          "Translation quality by number of English words (1–5) and all tiers together",
                          "mean sentence chrF++, 95% bootstrap CI; 'All' = pooled test set; dashed = the same sentences "
                          "from their clean source (control): where it moves too, the change is not caused by English")
        else:
            fig_intensity(systems, tab, by, "fig04_quality_by_ratio_bin.png",
                          "Translation quality by English-token ratio bin and all bins together",
                          "ratio = English words / words in the code-mixed source; mean sentence chrF++, 95% bootstrap "
                          "CI; dashed = the same sentences from their clean source (control)")
    # continuous ratio view (binned means every 5 pp + LOWESS)
    from statsmodels.nonparametric.smoothers_lowess import lowess
    dirs = [C.direction_name(*d) for d in C.CORE_DIRECTIONS]
    fig, axes = plt.subplots(1, len(dirs), figsize=(3.3 * len(dirs), 3.4), sharey=False)
    for ax, d in zip(axes, dirs):
        for s in model_systems(systems):
            g = with_bins(systems[s])
            g = g[g.direction == d]
            if not len(g):
                continue
            x, y = g.rr.values * 100, g.chrf.values
            lw = lowess(y, x, frac=0.5, return_sorted=True)
            ax.plot(lw[:, 0], lw[:, 1], color=color(s), lw=2, label=disp(s))
            bins = np.arange(0, 90, 10)
            cut = pd.cut(x, bins)
            bm = pd.Series(y).groupby(cut).agg(["mean", "size"])
            ctr = [iv.mid for iv in bm.index]
            ok = bm["size"].values >= 10
            ax.scatter(np.array(ctr)[ok], bm["mean"].values[ok], color=color(s), s=16, marker=marker(s),
                       edgecolors=P.SURFACE, linewidths=1, zorder=3)
        partner = CLEAN_PARTNER.get(d)
        if partner:  # clean-source control: same sentences, plotted at the ratio of their code-mixed version
            main = MAIN["sys"]
            m_ = with_bins(systems[main])
            rr = m_[m_.direction == d].set_index("uid").rr
            cl = m_[m_.direction == partner]
            lw = lowess(cl.chrf.values, cl.uid.map(rr).values * 100, frac=0.5, return_sorted=True)
            ax.plot(lw[:, 0], lw[:, 1], color=P.INK2, lw=1.4, ls="--",
                    label=f"clean source, same sentences ({disp(main).split(' ')[0]})")
        for lo, hi, lab in C.RATIO_BINS[:-1]:
            ax.axvline(hi * 100, color=P.GRID, lw=0.8)
        ax.set_title(d.replace("->", " → "), fontsize=10.5, pad=8)
        ax.set_xlabel("English-token ratio (%)")
        if d == dirs[0]:
            ax.set_ylabel("sentence chrF++")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02))
    fig_title(fig, "Dose–response: quality as a continuous function of English ratio",
              "line = LOWESS fit over all test sentences; dots = 10-pp bin means (n ≥ 10); vertical rules = 20/40/60% "
              "bin edges;\ndashed = the same sentences from their clean source (C2 for C3, C1 for C4), placed at the ratio of their "
              "code-mixed version: the rise below 20% is shared by this control, so it is not an English effect",
              y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig05_ratio_dose_response.png")


# ============================================================================ D tier x ratio
def analysis_D(systems, main):
    dirs = ["C3->C6", "C4->C7", "C4->C6", "C3->C9"]
    fig, axes = plt.subplots(1, len(dirs), figsize=(4.2 * len(dirs), 3.6))
    rows = []
    for ax, d in zip(axes, dirs):
        g = with_bins(systems[main])
        g = g[g.direction == d]
        mean = g.pivot_table(index="tier", columns="rb", values="chrf", aggfunc="mean").reindex(
            index=C.TIERS, columns=C.RATIO_LABELS)
        n = g.pivot_table(index="tier", columns="rb", values="chrf", aggfunc="size").reindex(
            index=C.TIERS, columns=C.RATIO_LABELS).fillna(0)
        show = mean.where(n >= 8)
        ax.grid(False)
        vals = show.values
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        ax.imshow(np.ma.masked_invalid(vals), cmap=P.SEQ_CMAP, vmin=vmin - 5, vmax=vmax, aspect="auto")
        for i in range(5):
            for j in range(4):
                if n.values[i, j] >= 8:
                    ax.text(j, i, f"{vals[i, j]:.0f}\n(n={int(n.values[i, j])})", ha="center", va="center",
                            fontsize=7.5, color="#ffffff" if vals[i, j] > (vmin + vmax) / 2 + 3 else P.INK)
                else:
                    ax.text(j, i, f"n={int(n.values[i, j])}", ha="center", va="center", fontsize=7,
                            color=P.NEUTRAL)
        ax.set_xticks(range(4), C.RATIO_LABELS, fontsize=8)
        ax.set_yticks(range(5), [str(t) for t in C.TIERS])
        ax.set_ylabel("English words (tier)" if d == dirs[0] else "")
        ax.set_xlabel("ratio bin")
        ax.set_title(d.replace("->", " → "), fontsize=10.5, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for t in C.TIERS:
            for rb in C.RATIO_LABELS:
                rows.append(dict(direction=d, tier=t, ratio_bin=rb, n=int(n.loc[t, rb]),
                                 chrf=mean.loc[t, rb]))
    fig_title(fig, f"Word count × ratio: joint view ({disp(main)})",
              "mean sentence chrF++ per cell (colour scaled per panel); cells with n < 8 left blank", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig06_tier_x_ratio_heatmap.png")
    to_md(pd.DataFrame(rows), TAB / "D_tier_x_ratio", ".2f")

    # same grid for the within-sentence English effect (Delta = mixed - clean)
    pairs = [("C4", "C1", "C6"), ("C3", "C2", "C6"), ("C4", "C1", "C8"), ("C3", "C2", "C8")]
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.6))
    drows = []
    for ax, (mixed, clean, tgt) in zip(axes, pairs):
        j = paired(systems[main], mixed, clean, tgt)
        mean = j.pivot_table(index="tier", columns="rb", values="delta", aggfunc="mean").reindex(
            index=C.TIERS, columns=C.RATIO_LABELS)
        n = j.pivot_table(index="tier", columns="rb", values="delta", aggfunc="size").reindex(
            index=C.TIERS, columns=C.RATIO_LABELS).fillna(0)
        vals = mean.where(n >= 8).values
        ax.grid(False)
        ax.imshow(np.ma.masked_invalid(vals), cmap=P.DIV_CMAP, vmin=-30, vmax=30, aspect="auto")
        for i in range(5):
            for k in range(4):
                if n.values[i, k] >= 8:
                    ax.text(k, i, f"{vals[i, k]:+.0f}\n(n={int(n.values[i, k])})", ha="center", va="center",
                            fontsize=7.5, color="#ffffff" if abs(vals[i, k]) > 20 else P.INK)
                else:
                    ax.text(k, i, f"n={int(n.values[i, k])}", ha="center", va="center", fontsize=7, color=P.NEUTRAL)
                drows.append(dict(pair=f"{mixed} vs {clean} → {tgt}", tier=C.TIERS[i], ratio_bin=C.RATIO_LABELS[k],
                                  n=int(n.values[i, k]), delta=mean.values[i, k]))
        ax.set_xticks(range(4), C.RATIO_LABELS, fontsize=8)
        ax.set_yticks(range(5), [str(t) for t in C.TIERS])
        ax.set_ylabel("English words (tier)" if mixed == pairs[0][0] and tgt == pairs[0][2] else "")
        ax.set_xlabel("ratio bin")
        ax.set_title(f"{mixed} vs {clean} → {tgt}", fontsize=10.5, pad=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig_title(fig, f"Word count × ratio: within-sentence effect of English ({disp(main)})",
              "mean Δ chrF++ (code-mixed − clean source, same sentence); blue = English helps, red = hurts; "
              "colour scale clipped at ±30; cells with n < 8 left blank", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig06b_tier_x_ratio_delta.png")
    to_md(pd.DataFrame(drows), TAB / "D_tier_x_ratio_delta", ".2f")


# ============================================================================ E count vs ratio
def analysis_E(systems):
    """Count vs ratio. Two outcomes:
    (1) absolute sentence chrF++ of the core directions, base controls = log length + dialect distance;
    (2) counterfactual Delta (mixed - clean, same sentence), base controls = log length + dialect distance. Each
        sentence is its own control, so sheet-level differences in reference style cancel out; dialect distance is
        kept as a covariate because it changes how much the clean source gives away (copyable words)."""
    import statsmodels.formula.api as smf
    rows, iso = [], []
    for s in model_systems(systems):
        df = systems[s]
        specs = []
        for d in [C.direction_name(*x) for x in C.CORE_DIRECTIONS]:
            g = with_bins(df[df.direction == d])
            g["y"] = g.chrf
            g["count"] = g.n_en_C3 if d.startswith("C3") else g.n_en
            specs.append(("absolute chrF++", d, g, "y ~ loglen + dd"))
        for mixed, clean, tgt in C.COUNTERFACTUAL_PAIRS:
            if f"{mixed}->{tgt}" not in set(df.direction) or f"{clean}->{tgt}" not in set(df.direction):
                continue
            j = paired(df, mixed, clean, tgt)
            j["y"] = j.delta
            j["count"] = j.n_en_C3 if mixed == "C3" else j.n_en
            specs.append(("Δ vs clean source", f"{mixed} vs {clean} → {tgt}", j, "y ~ loglen + dd"))
        for outcome, lab, g, base in specs:
            g = g.copy()
            if len(g) < 50:
                continue
            g["loglen"] = np.log(g.n_words)
            g["dd"] = g.dialect_distance
            g["ratio"] = g.rr
            grp = pd.factorize(g.group_id.astype(str))[0]
            fits = {nm: smf.ols(f, g).fit(cov_type="cluster", cov_kwds={"groups": grp})
                    for nm, f in [("base", base), ("count", base + " + count"), ("ratio", base + " + ratio"),
                                  ("both", base + " + count + ratio")]}
            full, sd = fits["both"], g[["count", "ratio"]].std()
            rows.append(dict(
                system=disp(s), key=s, outcome=outcome, direction=lab, n=len(g),
                r2_base=fits["base"].rsquared,
                dr2_count=fits["count"].rsquared - fits["base"].rsquared,
                dr2_ratio=fits["ratio"].rsquared - fits["base"].rsquared,
                dr2_count_given_ratio=full.rsquared - fits["ratio"].rsquared,
                dr2_ratio_given_count=full.rsquared - fits["count"].rsquared,
                aic_count=fits["count"].aic, aic_ratio=fits["ratio"].aic,
                beta_count_std=full.params["count"] * sd["count"] / g.y.std(), p_count=full.pvalues["count"],
                beta_ratio_std=full.params["ratio"] * sd["ratio"] / g.y.std(), p_ratio=full.pvalues["ratio"],
                better=("ratio" if fits["ratio"].aic < fits["count"].aic - 2 else
                        "count" if fits["count"].aic < fits["ratio"].aic - 2 else "tie (|ΔAIC| ≤ 2)"),
            ))
            # iso-count (ratio varies inside a tier) and iso-ratio (count varies inside a ratio bin)
            for t_ in C.TIERS:
                h = g[g.tier == t_]
                if len(h) >= 20 and h.ratio.nunique() > 3:
                    r, p = stats.spearmanr(h.ratio, h.y)
                    iso.append(dict(system=disp(s), key=s, outcome=outcome, direction=lab,
                                    kind="ratio | fixed count", level=str(t_), n=len(h), rho=r, p=p))
            for rb in C.RATIO_LABELS:
                h = g[g.rb == rb]
                if len(h) >= 20 and h["count"].nunique() > 2:
                    r, p = stats.spearmanr(h["count"], h.y)
                    iso.append(dict(system=disp(s), key=s, outcome=outcome, direction=lab,
                                    kind="count | fixed ratio bin", level=rb, n=len(h), rho=r, p=p))
    t = pd.DataFrame(rows)
    to_md(t.drop(columns=["key"]), TAB / "E_count_vs_ratio_regression", ".4f")
    SUMMARY["E_count_vs_ratio"] = t.drop(columns=["key"]).round(4).to_dict(orient="records")
    es = t[["system", "outcome", "direction", "dr2_count", "dr2_ratio", "dr2_count_given_ratio",
            "dr2_ratio_given_count", "better"]].copy()
    for c in ["dr2_count", "dr2_ratio", "dr2_count_given_ratio", "dr2_ratio_given_count"]:
        es[c] = (es[c] * 100).round(2)
    es.columns = ["system", "outcome", "direction", "ΔR² count (%)", "ΔR² ratio (%)", "unique count (%)",
                  "unique ratio (%)", "better by AIC"]
    to_md(es, TAB / "E_summary", ".2f")
    iso = pd.DataFrame(iso)
    iso["p_holm"] = np.nan
    for _, idx in iso.groupby(["system", "outcome"]).groups.items():
        iso.loc[idx, "p_holm"] = holm(iso.loc[idx, "p"].values)
    to_md(iso.drop(columns=["key"]), TAB / "E_iso_count_iso_ratio", ".4f")
    SUMMARY["E_iso"] = iso.drop(columns=["key"]).round(4).to_dict(orient="records")

    # fig07 (main model, counterfactual outcome): unique R^2 + iso correlations
    main = MAIN["sys"]
    tm = t[(t.key == main) & (t.outcome == "Δ vs clean source")].reset_index(drop=True)
    im = iso[(iso.key == main) & (iso.outcome == "Δ vs clean source")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    x = np.arange(len(tm))
    ax.bar(x - 0.2, tm.dr2_count_given_ratio * 100, width=0.38, color=COUNT_COL, label="count | controls, ratio")
    ax.bar(x + 0.2, tm.dr2_ratio_given_count * 100, width=0.38, color=RATIO_COL, label="ratio | controls, count")
    for xi, r in zip(x, tm.itertuples()):
        ax.text(xi - 0.2, r.dr2_count_given_ratio * 100 + 0.15, f"{r.dr2_count_given_ratio * 100:.1f}",
                ha="center", fontsize=7.5, color=P.INK)
        ax.text(xi + 0.2, r.dr2_ratio_given_count * 100 + 0.15, f"{r.dr2_ratio_given_count * 100:.1f}",
                ha="center", fontsize=7.5, color=P.INK)
    ax.set_xticks(x, [d.replace(" → ", "\n→ ") for d in tm.direction], fontsize=8)
    ax.set_ylabel("unique variance in Δ explained (ΔR², %)")
    ax.set_title("Unique contribution beyond length + dialect distance", pad=8, fontsize=10.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    prs = tm.direction.tolist()
    for i, (kind, col, mk) in enumerate([("ratio | fixed count", RATIO_COL, "o"),
                                          ("count | fixed ratio bin", COUNT_COL, "s")]):
        h = im[im.kind == kind]
        for j_, pr in enumerate(prs):
            hh = h[h.direction == pr]
            xs = np.full(len(hh), j_ * 2.0 + i * 0.7) + np.linspace(-0.18, 0.18, len(hh)) if len(hh) else []
            ax.scatter(xs, hh.rho, s=28, color=col, marker=mk, edgecolors=P.SURFACE, linewidths=1,
                       label=kind if j_ == 0 else None, zorder=3)
            if len(hh):
                ax.plot([j_ * 2.0 + i * 0.7 - 0.25, j_ * 2.0 + i * 0.7 + 0.25], [hh.rho.median()] * 2, color=col,
                        lw=2.2)
    ax.axhline(0, color=P.INK2, lw=0.9)
    ax.set_xticks([j_ * 2.0 + 0.35 for j_ in range(len(prs))], [d.replace(" → ", "\n→ ") for d in prs], fontsize=8)
    ax.set_ylabel("Spearman ρ with Δ chrF++")
    ax.set_title("Iso-count vs iso-ratio correlations (dot = one tier or bin; bar = median)", pad=8, fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    fig_title(fig, f"Is word count or mixing ratio the better predictor of the English penalty? ({disp(main)})",
              "outcome = within-sentence Δ chrF++ (mixed − clean source); OLS controlling for log length and dialect "
              "distance, cluster-robust by base sentence", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig07_count_vs_ratio.png")


# ============================================================================ F counterfactual
def paired(df, mixed, clean, tgt, col="chrf"):
    a = df[df.direction == f"{mixed}->{tgt}"].set_index("uid")
    b = df[df.direction == f"{clean}->{tgt}"].set_index("uid")
    j = a.join(b[[col]], rsuffix="_clean", how="inner")
    j["delta"] = j[col] - j[f"{col}_clean"]
    lat = mixed == "C3"
    j["rb"] = j.ratio_bin_C3 if lat else j.ratio_bin
    j["rr"] = j.en_ratio_C3 if lat else j.en_ratio
    return j.reset_index()


def analysis_F(systems, main):
    rows, wins = [], []
    pairs = [p for p in C.COUNTERFACTUAL_PAIRS]
    for s in model_systems(systems):
        df = systems[s]
        for mixed, clean, tgt in pairs:
            if f"{mixed}->{tgt}" not in set(df.direction) or f"{clean}->{tgt}" not in set(df.direction):
                continue
            j = paired(df, mixed, clean, tgt)
            for by, col in [("tier", "tier"), ("ratio_bin", "rb")]:
                levels, labels, _ = group_axis(by)
                for lv, lab in list(zip(levels, labels)) + [(None, "All")]:
                    g = j if lv is None else j[j[col] == lv]
                    m, lo, hi = boot_ci(g.delta)
                    rows.append(dict(system=disp(s), key=s, pair=f"{mixed} vs {clean} → {tgt}", by=by, level=lab,
                                     n=len(g), mean=m, lo=lo, hi=hi, p=wilcoxon_p(g.delta),
                                     helps=(g.delta > 0).mean(), hurts=(g.delta < 0).mean(),
                                     ties=(g.delta == 0).mean(),
                                     chrf_mixed=g.chrf.mean(), chrf_clean=g.chrf_clean.mean()))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for (sname, pair, by), idx in t.groupby(["system", "pair", "by"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)
    t["verdict"] = np.where((t.p_holm < 0.05) & (t["mean"] > 0), "anchor",
                            np.where((t.p_holm < 0.05) & (t["mean"] < 0), "noise", "n.s."))
    to_md(t.drop(columns=["key"]), TAB / "F_counterfactual_anchor_noise", ".3f")
    # compact report tables: main model by level, and every model pooled
    sym = {"anchor": " ▲", "noise": " ▼", "n.s.": ""}
    t["cell"] = [fmt_ci(m, lo, hi) + sym[v] for m, lo, hi, v in zip(t["mean"], t.lo, t.hi, t.verdict)]
    for by, tag in [("tier", "wordcount"), ("ratio_bin", "ratio")]:
        h = t[(t.key == main) & (t.by == by)]
        w = h.pivot_table(index="pair", columns="level", values="cell", aggfunc="first", sort=False)
        levels = [str(x) for x in (C.TIERS if by == "tier" else C.RATIO_LABELS)] + ["All"]
        w = w[[c for c in levels if c in w.columns]].reset_index()
        to_md(w, TAB / f"F_summary_{tag}")
        hs = h.pivot_table(index="pair", columns="level", values="hurts", aggfunc="first", sort=False)
        to_md((hs[[c for c in levels if c in hs.columns]] * 100).round(0).reset_index(),
              TAB / f"F_share_hurt_{tag}", ".0f")
    pooled = t[(t.by == "tier") & (t.level == "All")].pivot_table(index="pair", columns="system", values="cell",
                                                                     aggfunc="first", sort=False)
    to_md(pooled.reset_index(), TAB / "F_summary_pooled_all_models")
    SUMMARY["F_counterfactual"] = t.drop(columns=["key"]).round(4).to_dict(orient="records")

    # fig08/fig09 : Delta by tier / ratio, one panel per counterfactual pair, lines per model
    for by, fname, ttl in [("tier", "fig08_anchor_noise_by_wordcount.png", "number of English words"),
                           ("ratio_bin", "fig09_anchor_noise_by_ratio.png", "English-token ratio")]:
        prs = t.pair.unique().tolist()
        fig, axes = plt.subplots(2, len(prs), figsize=(3.6 * len(prs), 6.4),
                                 gridspec_kw=dict(height_ratios=[1.5, 1]), squeeze=False)
        for c, pr in enumerate(prs):
            ax = axes[0, c]
            series = []
            for s in model_systems(systems):
                tb = t[(t.key == s) & (t.pair == pr) & (t.by == by)][["level", "n", "mean", "lo", "hi"]]
                if len(tb):
                    series.append((disp(s), color(s), marker(s), tb))
            draw_group_lines(ax, by, series, ylabel="Δ chrF++ (mixed − clean)" if c == 0 else None, zero=True)
            yl = ax.get_ylim()
            span = yl[1] - yl[0]
            top, bot = max(yl[1], 0.12 * span), min(yl[0], -0.12 * span)
            ax.axhspan(0, top, color=P.ANCHOR_COLOR, alpha=0.05, lw=0)
            ax.axhspan(bot, 0, color=P.NOISE_COLOR, alpha=0.05, lw=0)
            ax.set_ylim(bot, top)
            ax.text(0.02, 0.97, "anchor ↑", transform=ax.transAxes, fontsize=8, color=P.ANCHOR_COLOR, va="top")
            ax.text(0.02, 0.03, "noise ↓", transform=ax.transAxes, fontsize=8, color=P.NOISE_COLOR, va="bottom")
            ax.set_title(pr, fontsize=10, pad=8)
            ax.set_xlabel("")
            if by != "tier":
                plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=7.5)
            # win/loss shares for the main model
            ax = axes[1, c]
            tb = t[(t.key == main) & (t.pair == pr) & (t.by == by)]
            xs = np.arange(len(tb))
            ax.bar(xs, tb.helps * 100, color=P.ANCHOR_COLOR, width=0.6, label="English helps (Δ > 0)")
            ax.bar(xs, -tb.hurts * 100, color=P.NOISE_COLOR, width=0.6, label="English hurts (Δ < 0)")
            for x_, h_, u_ in zip(xs, tb.helps, tb.hurts):
                ax.text(x_, h_ * 100 + 2, f"{h_ * 100:.0f}", ha="center", fontsize=7, color=P.INK)
                ax.text(x_, -u_ * 100 - 2, f"{u_ * 100:.0f}", ha="center", va="top", fontsize=7, color=P.INK)
            ax.axhline(0, color=P.INK2, lw=0.9)
            ax.set_xticks(xs, tb.level, fontsize=7.5 if by != "tier" else 8.5)
            if by != "tier":
                plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            ax.set_ylim(-118, 112)
            ax.set_yticks([-100, -50, 0, 50, 100], ["100", "50", "0", "50", "100"])
            if c == 0:
                ax.set_ylabel(f"% sentences\n({disp(main).split(' ')[0]})")
            ax.set_xlabel(group_axis(by)[2] if by == "tier" else "ratio bin", fontsize=8.5)
        h, l = axes[0, 0].get_legend_handles_labels()
        h2, l2 = axes[1, 0].get_legend_handles_labels()
        fig.legend(h + h2, l + l2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.0), fontsize=8)
        fig_title(fig, f"Anchor or noise? Counterfactual effect of English, by {ttl}",
                  "same sentence translated from its code-mixed vs its clean source (same target); "
                  "top: mean Δ chrF++ with 95% bootstrap CI; bottom: share of sentences helped vs hurt", y=1.0)
        fig.tight_layout()
        P.save(fig, FIG / fname)

    # fig10: English continuum 0% (clean) -> k words -> 100% (English source)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (clean, mixed, tgt) in zip(axes, [("C1", "C4", "C6"), ("C2", "C3", "C6")]):
        for s in model_systems(systems):
            df = systems[s]
            if f"{mixed}->{tgt}" not in set(df.direction) or f"{clean}->{tgt}" not in set(df.direction):
                continue
            xs, ys, lo_, hi_ = [], [], [], []
            m, lo, hi = boot_ci(df[df.direction == f"{clean}->{tgt}"].chrf)
            xs.append(0); ys.append(m); lo_.append(lo); hi_.append(hi)
            g = with_bins(df[df.direction == f"{mixed}->{tgt}"])
            for tr in C.TIERS:
                h = g[g.tier == tr]
                m, lo, hi = boot_ci(h.chrf)
                xs.append(h.rr.mean() * 100); ys.append(m); lo_.append(lo); hi_.append(hi)
            if f"C5->{tgt}" in set(df.direction):
                m, lo, hi = boot_ci(df[df.direction == f"C5->{tgt}"].chrf)
                xs.append(100); ys.append(m); lo_.append(lo); hi_.append(hi)
            ys, lo_, hi_ = map(np.array, (ys, lo_, hi_))
            ax.errorbar(xs, ys, yerr=[ys - lo_, hi_ - ys], color=color(s), marker=marker(s), lw=2, ms=6,
                        elinewidth=1, capsize=0, label=disp(s), markeredgecolor=P.SURFACE)
        ax.set_xlabel("share of English in the source (%)")
        ax.set_title(f"{clean} (0%) → {mixed} (tiers 1–5) → C5 (100%)   ⟶  {tgt}", fontsize=10, pad=8)
        import matplotlib.transforms as mtrans
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        ax.text(1.5, 0.04, f"clean {clean}", transform=tr, fontsize=8, color=P.INK2)
        ax.text(98.5, 0.04, "English C5", transform=tr, fontsize=8, color=P.INK2, ha="right")
        ax.text(26, 0.04, f"code-mixed {mixed}, tiers 1–5", transform=tr, fontsize=8, color=P.INK2, ha="center")
    axes[0].set_ylabel("mean sentence chrF++")
    axes[0].legend(loc="upper right")
    fig_title(fig, "The English continuum: from clean Bangla to code-mixed to full English",
              "x = mean English-token share of each source condition; tiers 1–5 sit at their measured "
              "mean ratio; 95% bootstrap CI", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig10_english_continuum.png")
    return t


# ============================================================================ G direct vs spillover
def analysis_G(systems, main):
    rows = []
    for s in model_systems(systems):
        df = systems[s]
        for mixed, clean, tgt in C.COUNTERFACTUAL_PAIRS:
            if f"{mixed}->{tgt}" not in set(df.direction) or f"{clean}->{tgt}" not in set(df.direction):
                continue
            for comp in ["slot_rec", "ctx_rec"]:
                j = paired(df, mixed, clean, tgt, col=comp)
                for by, col in [("tier", "tier"), ("ratio_bin", "rb")]:
                    levels, labels, _ = group_axis(by)
                    for lv, lab in list(zip(levels, labels)) + [(None, "All")]:
                        g = j if lv is None else j[j[col] == lv]
                        m, lo, hi = boot_ci(g.delta * 100)
                        rows.append(dict(system=disp(s), key=s, pair=f"{mixed} vs {clean} → {tgt}",
                                         component="direct (slot words)" if comp == "slot_rec"
                                         else "spillover (context words)",
                                         by=by, level=lab, n=int(g.delta.notna().sum()), mean=m, lo=lo, hi=hi,
                                         p=wilcoxon_p(g.delta),
                                         rec_mixed=g[comp].mean() * 100, rec_clean=g[f"{comp}_clean"].mean() * 100))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, idx in t.groupby(["system", "pair", "component", "by"]).groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)
    to_md(t.drop(columns=["key"]), TAB / "G_direct_vs_spillover", ".3f")
    t["cell"] = [fmt_ci(m, lo, hi) for m, lo, hi in zip(t["mean"], t.lo, t.hi)]
    comp = t[(t.by == "tier") & (t.level == "All")].pivot_table(index=["pair", "system"], columns="component",
                                                                   values="cell", aggfunc="first", sort=False)
    to_md(comp.reset_index(), TAB / "G_summary_pooled")
    for by, tag in [("tier", "wordcount"), ("ratio_bin", "ratio")]:
        h = t[(t.key == main) & (t.by == by)]
        w = h.pivot_table(index=["pair", "component"], columns="level", values="cell", aggfunc="first", sort=False)
        levels = [str(x) for x in (C.TIERS if by == "tier" else C.RATIO_LABELS)] + ["All"]
        to_md(w[[c for c in levels if c in w.columns]].reset_index(), TAB / f"G_summary_{tag}")
    SUMMARY["G_direct_spillover"] = t[t.level == "All"].drop(columns=["key"]).round(3).to_dict(orient="records")

    prs = [f"{m} vs {c} → {tg}" for m, c, tg in C.COUNTERFACTUAL_PAIRS if tg == "C6"]
    for by, fname in [("tier", "fig11_direct_vs_spillover_wordcount.png"),
                      ("ratio_bin", "fig11b_direct_vs_spillover_ratio.png")]:
        fig, axes = plt.subplots(len(prs), 2, figsize=(10.5, 3.3 * len(prs)), squeeze=False, sharey="row")
        for r_, pr in enumerate(prs):
            for c_, comp in enumerate(["direct (slot words)", "spillover (context words)"]):
                ax = axes[r_, c_]
                series = []
                for s in model_systems(systems):
                    tb = t[(t.key == s) & (t.pair == pr) & (t.component == comp) & (t.by == by)]
                    if len(tb):
                        series.append((disp(s), color(s), marker(s), tb[["level", "n", "mean", "lo", "hi"]]))
                draw_group_lines(ax, by, series, ylabel="Δ recall, pp (mixed − clean)" if c_ == 0 else None,
                                 zero=True)
                ax.tick_params(axis="y", labelleft=True)
                ax.set_title(f"{pr}: {comp}", fontsize=10, pad=8)
                if by != "tier":
                    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.0))
        fig_title(fig, "Where does the effect act? Direct (switched words) vs spillover (surrounding words)",
                  "slot words = Sylheti words whose position English occupies in the code-mixed reference; "
                  "context = all shared words; Δ in percentage points, 95% CI", y=1.0)
        fig.tight_layout()
        P.save(fig, FIG / fname)

    # token-type breakdown of the sentence-level effect for the main model (C4 vs C1 -> C6, C3 vs C2 -> C6)
    order = {"POS of English words": ["only nouns", "includes adj./adv. (no verb)", "includes a verb",
                                      "function words / other"],
             "loanword status": ["fresh switch", "established loanword"],
             "span structure (tiers ≥ 2)": ["one contiguous span", "scattered switches"],
             "position of first English word": ["sentence-initial", "medial", "sentence-final"]}

    def pos_class(p):
        st = set(p)
        if st <= {"NOUN", "PROPN", "NUM"}:
            return "only nouns"
        if "VERB" in st:
            return "includes a verb"
        if st & {"ADJ", "ADV"}:
            return "includes adj./adv. (no verb)"
        return "function words / other"

    trows = []
    for s_ in model_systems(systems):
        df_ = systems[s_]
        for mixed, clean, tgt in [("C4", "C1", "C6"), ("C3", "C2", "C6")]:
            if f"{mixed}->{tgt}" not in set(df_.direction) or f"{clean}->{tgt}" not in set(df_.direction):
                continue
            j = paired(df_, mixed, clean, tgt)
            js = paired(df_, mixed, clean, tgt, col="slot_rec")[["uid", "delta"]].rename(columns={"delta": "d_slot"})
            j = j.merge(js, on="uid")
            loan = j.loan_flags.map(json.loads)
            cats = {
                "POS of English words": j.en_pos.map(json.loads).map(pos_class),
                "loanword status": loan.map(lambda l: "established loanword" if any(l) else "fresh switch"),
                "span structure (tiers ≥ 2)": pd.Series(np.where(j.tier < 2, None,
                                                                 np.where(j.n_spans == 1, "one contiguous span",
                                                                          "scattered switches")), index=j.index),
                "position of first English word": pd.cut(j.first_en_pos, [-0.01, 0.2, 0.8, 1.01],
                                                          labels=["sentence-initial", "medial",
                                                                  "sentence-final"]).astype(str),
            }
            for fam, lab in cats.items():
                keep = lab.notna() & ~lab.isin(["None", "nan"])
                counts = lab[keep].value_counts()
                lvls = [lv for lv in order[fam] if counts.get(lv, 0) >= 12]
                sub = keep & lab.isin(lvls)
                am, alo, ahi = adjusted_means(j.delta[sub], lab[sub], j.tier[sub], lvls)
                for k, lv in enumerate(lvls):
                    g = j[sub & (lab == lv)]
                    m, lo, hi = boot_ci(g.delta)
                    ms_, los, his = boot_ci(g.d_slot * 100)
                    trows.append(dict(system=disp(s_), key=s_, pair=f"{mixed} vs {clean} → {tgt}", family=fam,
                                      level=lv, n=len(g), mean=m, lo=lo, hi=hi, p=wilcoxon_p(g.delta),
                                      adj_mean=am[k], adj_lo=alo[k], adj_hi=ahi[k], slot_mean=ms_, slot_lo=los,
                                      slot_hi=his))
    tt = pd.DataFrame(trows)
    tt["p_holm"] = np.nan
    for _, idx in tt.groupby("system").groups.items():
        tt.loc[idx, "p_holm"] = holm(tt.loc[idx, "p"].values)
    to_md(tt.drop(columns=["key"]), TAB / "G_token_type_effects", ".3f")
    SUMMARY["G_token_type"] = tt.drop(columns=["key"]).round(3).to_dict(orient="records")
    tt["cell"] = [fmt_ci(m, lo, hi) for m, lo, hi in zip(tt.adj_mean, tt.adj_lo, tt.adj_hi)]
    w = tt.pivot_table(index=["pair", "family", "level"], columns="system", values="cell", aggfunc="first",
                       sort=False)
    to_md(w.reset_index(), TAB / "G_token_type_summary")
    tt = tt[tt.key == main].reset_index(drop=True)
    import matplotlib.transforms as mtrans
    fams = tt.family.unique().tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.36 * len(tt) / 2 + 3.2))
    for ax, pr in zip(axes, tt.pair.unique()):
        h = tt[tt.pair == pr].reset_index(drop=True)
        ylabels, y = [], 0
        ys = []
        tr = mtrans.blended_transform_factory(ax.transAxes, ax.transData)
        for fam in fams:
            hh = h[h.family == fam]
            ax.text(0.0, y - 0.15, fam.upper(), transform=tr, fontsize=7.2, color=P.INK2, va="bottom",
                    fontweight="semibold")
            y += 0.9
            for r in hh.itertuples():
                ys.append(y)
                ylabels.append(f"{r.level}  (n={r.n})")
                col = P.ANCHOR_COLOR if r.adj_mean > 0 else P.NOISE_COLOR
                ax.plot([r.adj_lo, r.adj_hi], [y, y], color=col, lw=1.4)
                ax.scatter([r.adj_mean], [y], color=col, s=34, zorder=3, edgecolors=P.SURFACE, linewidths=1,
                           label="tier-adjusted mean, 95% CI" if not ys[:-1] else None)
                ax.scatter([r.mean], [y], facecolors="none", edgecolors=P.NEUTRAL, s=30, zorder=2, linewidths=1.2,
                           label="raw mean" if not ys[:-1] else None)
                y += 1
            y += 0.8
        ax.axvline(0, color=P.INK2, lw=0.9)
        ax.set_yticks(ys, ylabels, fontsize=7.8)
        ax.set_ylim(max(ys) + 0.8, -1.1)  # inverted; leaves room for the first family label
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ chrF++ (mixed − clean)")
        ax.set_title(pr, fontsize=10, pad=8)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig_title(fig, f"Which English insertions act as anchors? ({disp(main)})",
              "sentence-level counterfactual Δ chrF++ by properties of the inserted English words, standardised to "
              "the same tier mix (tier fixed effects); blue = helps, red = hurts; hollow = unadjusted mean", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig12_anchor_by_token_type.png")


# ============================================================================ H dialect fidelity
def analysis_H(systems, main, proc):
    c1 = proc.set_index("uid").C1.map(T.normalize_eval)
    c2 = proc.set_index("uid").C2.map(lambda s: T.normalize_eval(s).lower())
    rows = []
    for s in model_systems(systems, with_copy=False):
        df = with_bins(systems[s])
        for d in ["C1->C6", "C2->C6", "C3->C6", "C4->C6", "C5->C6", "C2->C8", "C3->C8", "C1->C8", "C4->C8"]:
            g = df[df.direction == d].copy()
            if not len(g):
                continue
            std = c1 if d.endswith("C6") else c2
            hyp = g.hypothesis.map(lambda h: T.normalize_eval(h) if isinstance(h, str) else "")
            if d.endswith("C8"):
                hyp = hyp.str.lower()
            g["collapse"] = (hyp.values == g.uid.map(std).values).astype(float)
            for by, col in [("tier", "tier"), ("ratio_bin", "rb")]:
                levels, labels, _ = group_axis(by)
                for lv, lab in list(zip(levels, labels)) + [(None, "All")]:
                    h = g if lv is None else g[g[col] == lv]
                    rows.append(dict(system=disp(s), key=s, direction=d, by=by, level=lab, n=len(h),
                                     dmr=h.dmr.mean() * 100, dmr_ctx=h.dmr_ctx.mean() * 100, sbl=h.sbl.mean() * 100,
                                     collapse=h.collapse.mean() * 100))
    t = pd.DataFrame(rows)
    to_md(t.drop(columns=["key"]), TAB / "H_dialect_fidelity", ".2f")
    hs = t[(t.by == "tier") & (t.level == "All")][["system", "direction", "dmr_ctx", "sbl", "collapse"]]
    hs.columns = ["system", "direction", "dialect-marker recall (%)", "Standard-Bangla leakage (%)",
                  "identity collapse (%)"]
    to_md(hs, TAB / "H_summary", ".1f")
    SUMMARY["H_dialect"] = t[t.level == "All"].drop(columns=["key"]).round(2).to_dict(orient="records")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    metrics = [("dmr_ctx", "Sylheti dialect-marker recall (%)"), ("sbl", "Standard-Bangla leakage (%)"),
               ("collapse", "identity collapse to Standard Bangla (%)")]
    conds = [("C1->C6", "clean Bangla C1", P.NEUTRAL, "o"), ("C4->C6", "code-mixed C4", MIX_C4, "o"),
             ("C2->C6", "clean romanised C2", P.NEUTRAL, "s"), ("C3->C6", "Banglish C3", MIX_C3, "s")]
    for ax, (m, lab) in zip(axes, metrics):
        for d, nm, col, mk in conds:
            tb = t[(t.key == main) & (t.direction == d) & (t.by == "tier")]
            if not len(tb):
                continue
            xs = list(range(5)) + [5.6]
            ax.plot(xs[:5], tb[m].values[:5], color=col, marker=mk, lw=2 if col != P.NEUTRAL else 1.4,
                    ms=5.5, label=nm, markeredgecolor=P.SURFACE,
                    alpha=1 if col != P.NEUTRAL else 0.9)
            ax.scatter([5.6], [tb[m].values[5]], color=col, marker=mk, s=40, edgecolors=P.SURFACE)
        ax.axvline(4.8, color=P.AXIS, lw=0.8)
        ax.set_xticks(list(range(5)) + [5.6], [str(x) for x in C.TIERS] + ["All"])
        ax.set_xlabel("English words inserted (tier)")
        ax.set_title(lab, fontsize=10, pad=8)
    axes[0].legend(fontsize=7.5)
    fig_title(fig, f"Does English push the model back to Standard Bangla? ({disp(main)}, target C6)",
              "marker recall excludes words in English slots; leakage counts only standard forms visible in BOTH "
              "clean and mixed sources (fair comparison); gray = clean-source counterpart", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig13_dialect_fidelity.png")


# ============================================================================ I English handling
def analysis_I(systems):
    rows = []
    for s in model_systems(systems, with_copy=True):
        df = with_bins(systems[s])
        for d, m in [("C3->C6", "uer"), ("C4->C6", "uer"), ("C3->C8", "uer"), ("C4->C8", "uer"),
                     ("C3->C9", "etr"), ("C4->C7", "etr"), ("C3->C7", "etr"), ("C4->C9", "etr")]:
            g = df[df.direction == d]
            if not len(g):
                continue
            for by, col in [("tier", "tier"), ("ratio_bin", "rb")]:
                levels, labels, _ = group_axis(by)
                for lv, lab in list(zip(levels, labels)) + [(None, "All")]:
                    h = g if lv is None else g[g[col] == lv]
                    mm, lo, hi = boot_ci(h[m] * 100)
                    rows.append(dict(system=disp(s), key=s, direction=d, metric=m, by=by, level=lab, n=len(h),
                                     mean=mm, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    to_md(t.drop(columns=["key"]), TAB / "I_english_handling", ".2f")
    t["cell"] = [fmt_ci(m, lo, hi) for m, lo, hi in zip(t["mean"], t.lo, t.hi)]
    isum = t[(t.by == "tier") & (t.level == "All")].pivot_table(index=["direction", "metric"], columns="system",
                                                                 values="cell", aggfunc="first", sort=False)
    to_md(isum.reset_index(), TAB / "I_summary")
    SUMMARY["I_english"] = t[t.level == "All"].drop(columns=["key"]).round(2).to_dict(orient="records")
    panels = [("C3->C8", "uer", "untranslated English left in C8 (%) ↓"),
              ("C4->C8", "uer", "untranslated English left in C8 (%) ↓"),
              ("C3->C9", "etr", "English correctly retained in C9 (%) ↑"),
              ("C4->C7", "etr", "English correctly retained in C7 (%) ↑")]
    for by, fname in [("tier", "fig14_english_handling_wordcount.png"), ("ratio_bin", "fig14b_english_handling_ratio.png")]:
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
        for ax, (d, m, lab) in zip(axes, panels):
            series = []
            for s in model_systems(systems):
                tb = t[(t.key == s) & (t.direction == d) & (t.by == by)]
                if len(tb):
                    series.append((disp(s), color(s), marker(s), tb[["level", "n", "mean", "lo", "hi"]]))
            draw_group_lines(ax, by, series)
            ax.set_title(f"{d.replace('->', ' → ')}: {lab}", fontsize=9, pad=8)
            if by != "tier":
                plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=7.5)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02))
        fig_title(fig, "Copy or translate? How models handle the inserted English words",
                  "C8 (romanised Sylheti) expects every English word translated, C7/C9 expect them kept; 95% bootstrap "
                  "CI. In Bangla-script C6 output, untranslated English stays below 1% at every level (table I)",
                  y=1.0)
        fig.tight_layout()
        P.save(fig, FIG / fname)


# ============================================================================ J error taxonomy
def error_labels(g):
    from rapidfuzz import fuzz
    out = pd.DataFrame(index=g.index)
    tgt = g.tgt_view.iloc[0]
    if tgt in ("C6", "C8"):
        out["untranslated English"] = (g.uer > 0) if "uer" in g and g.uer.notna().any() else False
        out["Standard-Bangla leakage"] = g.sbl.fillna(0) > 0
        out["missed dialect markers (<50%)"] = g.dmr_ctx.fillna(1) < 0.5
        out["wrong script"] = g.script_ok.fillna(1) < 0.9
    else:
        out["over-translated English"] = g.etr.fillna(1) < 1
    out["omission (len < 0.75×ref)"] = g.len_ratio < 0.75
    out["addition (len > 1.33×ref)"] = g.len_ratio > 1.33

    def drift(h, r):
        hw, rw = [w.lower() for w in T.words(h)], [w.lower() for w in T.words(r)]
        rs = set(rw)
        miss = [w for w in hw if w not in rs]
        if not hw:
            return False
        near = sum(any(fuzz.ratio(w, x) >= 75 for x in rw) for w in miss)
        return near / len(hw) >= 0.2
    out["spelling drift (near-miss words ≥20%)"] = [drift(h if isinstance(h, str) else "", r)
                                                    for h, r in zip(g.hypothesis, g.reference)]
    out["exact match"] = g.exact > 0
    return out.astype(float)


def analysis_J(systems, main):
    rows = []
    df = with_bins(systems[main])
    for d in [C.direction_name(*x) for x in C.CORE_DIRECTIONS]:
        g = df[df.direction == d]
        lab = error_labels(g)
        for by, col in [("tier", "tier"), ("ratio_bin", "rb")]:
            levels, labels, _ = group_axis(by)
            for lv, lb in list(zip(levels, labels)) + [(None, "All")]:
                idx = g.index if lv is None else g.index[g[col] == lv]
                for cat in lab.columns:
                    rows.append(dict(direction=d, by=by, level=lb, category=cat, n=len(idx),
                                     rate=lab.loc[idx, cat].mean() * 100))
    t = pd.DataFrame(rows)
    to_md(t, TAB / "J_error_taxonomy", ".2f")
    SUMMARY["J_errors_all"] = t[t.level == "All"].round(2).to_dict(orient="records")
    for by, fname in [("tier", "fig15_error_taxonomy_wordcount.png"), ("ratio_bin", "fig15b_error_taxonomy_ratio.png")]:
        dirs = ["C3->C6", "C4->C6", "C4->C7", "C3->C9"]
        fig, axes = plt.subplots(1, len(dirs), figsize=(4.3 * len(dirs), 3.9))
        for ax, d in zip(axes, dirs):
            h = t[(t.direction == d) & (t.by == by)]
            M = h.pivot_table(index="category", columns="level", values="rate", sort=False)
            M = M[[c for c in group_axis(by)[1] + ["All"] if c in M.columns]]
            ax.grid(False)
            ax.imshow(M.values, cmap=P.SEQ_CMAP, vmin=0, vmax=100, aspect="auto")
            for i in range(M.shape[0]):
                for j_ in range(M.shape[1]):
                    v = M.values[i, j_]
                    ax.text(j_, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if v > 55 else P.INK)
            ax.set_xticks(range(M.shape[1]), M.columns, fontsize=7.5, rotation=0 if by == "tier" else 30,
                          ha="center" if by == "tier" else "right")
            ax.set_yticks(range(M.shape[0]), M.index if d == dirs[0] or True else [""] * M.shape[0], fontsize=7.5)
            ax.axvline(M.shape[1] - 1.5, color=P.SURFACE, lw=3)
            ax.set_title(d.replace("->", " → "), fontsize=10, pad=8)
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig_title(fig, f"Automatic error taxonomy by {'word-count tier' if by == 'tier' else 'ratio bin'} "
                       f"({disp(main)})",
                  "% of test sentences showing each error (multi-label); last column = all levels together", y=1.0)
        fig.tight_layout()
        P.save(fig, FIG / fname)


# ============================================================================ K metric agreement
def analysis_K(systems, main):
    rows = []
    df = with_bins(systems[main])
    dirs = [C.direction_name(*x) for x in C.CORE_DIRECTIONS]
    for d in dirs:
        g = df[df.direction == d]
        levels = [("tier", t_, str(t_)) for t_ in C.TIERS] + [("all", None, "All")] + \
                 [("ratio_bin", rb, rb) for rb in C.RATIO_LABELS]
        for by, lv, lab in levels:
            h = g if by == "all" else g[(g.tier if by == "tier" else g.rb) == lv]
            for a, b in [("chrf", "bleu"), ("chrf", "semsim"), ("bleu", "semsim")]:
                if a in h and b in h and h[b].notna().sum() > 10:
                    r, _ = stats.spearmanr(h[a], h[b], nan_policy="omit")
                    rows.append(dict(direction=d, by=by, level=lab, pair=f"{a}~{b}", rho=r, n=len(h)))
    t = pd.DataFrame(rows)
    to_md(t, TAB / "K_metric_agreement", ".3f")
    SUMMARY["K_metric_agreement_all"] = t[t.level == "All"].round(3).to_dict(orient="records")
    sem_note = ""
    if "copy__baseline" in systems:  # validity check for the semantic metric
        cp = systems["copy__baseline"]
        SUMMARY["K_semsim_copy_C5C6"] = float(cp[cp.direction == "C5->C6"].semsim.mean())
        SUMMARY["K_chrf_copy_C5C6"] = float(cp[cp.direction == "C5->C6"].chrf.mean())
        sem_note = (f"; validity check: copying the English source unchanged (C5 → C6) scores LaBSE "
                    f"{SUMMARY['K_semsim_copy_C5C6']:.0f} but chrF++ {SUMMARY['K_chrf_copy_C5C6']:.1f}")
    cols = [str(x) for x in C.TIERS] + ["All"] + C.RATIO_LABELS
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
    for ax, pr in zip(axes, ["chrf~bleu", "chrf~semsim", "bleu~semsim"]):
        M = t[t.pair == pr].pivot_table(index="direction", columns="level", values="rho", sort=False)
        M = M.reindex(index=dirs, columns=cols)
        ax.grid(False)
        ax.imshow(M.values, cmap=P.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for k in range(M.shape[1]):
                v = M.values[i, k]
                if not np.isnan(v):
                    ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                            color="#ffffff" if v > 0.6 else P.INK)
        ax.axvline(4.5, color=P.SURFACE, lw=3)
        ax.axvline(5.5, color=P.SURFACE, lw=3)
        ax.set_xticks(range(len(cols)), cols, fontsize=7.5, rotation=35, ha="right")
        ax.set_yticks(range(len(dirs)), [d.replace("->", " → ") for d in dirs], fontsize=8.5)
        ax.set_title(pr.replace("~", " vs ").replace("chrf", "chrF++").replace("bleu", "BLEU").replace(
            "semsim", "LaBSE"), fontsize=10, pad=8)
        ax.set_xlabel("tier 1–5  |  all  |  ratio bin", fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig_title(fig, f"Do automatic metrics agree as mixing intensifies? ({disp(main)})",
              "sentence-level Spearman ρ between metrics within each tier and each ratio bin" + sem_note, y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig16_metric_agreement.png")


# ============================================================================ L sensitivity slopes
def analysis_L(systems):
    import statsmodels.formula.api as smf
    rows = []
    for s in model_systems(systems, with_copy=True):
        df = with_bins(systems[s])
        for d in [C.direction_name(*x) for x in C.CORE_DIRECTIONS]:
            g = df[df.direction == d].copy()
            if len(g) < 50:
                continue
            g["r10"] = g.rr * 10
            g["loglen"] = np.log(g.n_words)
            for nm, f in [("raw", "chrf ~ r10"), ("length-adjusted", "chrf ~ r10 + loglen")]:
                fit = smf.ols(f, g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.group_id)[0]})
                lo, hi = fit.conf_int().loc["r10"]
                rows.append(dict(system=disp(s), key=s, direction=d, model=nm, slope_per_10pp=fit.params["r10"],
                                 lo=lo, hi=hi, p=fit.pvalues["r10"]))
            fit = smf.ols("chrf ~ tier + loglen", g).fit(cov_type="cluster",
                                                          cov_kwds={"groups": pd.factorize(g.group_id)[0]})
            lo, hi = fit.conf_int().loc["tier"]
            rows.append(dict(system=disp(s), key=s, direction=d, model="per extra English word (length-adj.)",
                             slope_per_10pp=fit.params["tier"], lo=lo, hi=hi, p=fit.pvalues["tier"]))
    t = pd.DataFrame(rows)
    to_md(t.drop(columns=["key"]), TAB / "L_sensitivity_slopes", ".3f")
    t["cell"] = [fmt_ci(m, lo, hi, 2) for m, lo, hi in zip(t.slope_per_10pp, t.lo, t.hi)]
    ls = t[t.model != "raw"].pivot_table(index=["direction", "model"], columns="system", values="cell",
                                         aggfunc="first", sort=False)
    to_md(ls.reset_index().rename(columns={"model": "slope"}), TAB / "L_summary")
    SUMMARY["L_slopes"] = t.drop(columns=["key"]).round(3).to_dict(orient="records")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=True)
    for ax, nm, xl in [(axes[0], "length-adjusted", "Δ chrF++ per +10 pp English ratio"),
                       (axes[1], "per extra English word (length-adj.)", "Δ chrF++ per extra English word")]:
        dirs = [C.direction_name(*x) for x in C.CORE_DIRECTIONS]
        ss = model_systems(systems, with_copy=True)
        for i, s in enumerate(ss):
            h = t[(t.key == s) & (t.model == nm)].set_index("direction").reindex(dirs)
            ys = np.arange(len(dirs)) + (i - (len(ss) - 1) / 2) * 0.17
            ax.errorbar(h.slope_per_10pp, ys, xerr=[h.slope_per_10pp - h.lo, h.hi - h.slope_per_10pp], fmt=marker(s),
                        color=color(s), ms=5.5, elinewidth=1.2, capsize=0, label=disp(s), markeredgecolor=P.SURFACE)
        ax.axvline(0, color=P.INK2, lw=0.9)
        ax.set_yticks(range(len(dirs)), [d.replace("->", " → ") for d in dirs])
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xl)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig_title(fig, "Mixing-sensitivity slopes: how fast quality changes as English increases",
              "OLS slope controlling for log sentence length, 95% cluster-robust CI; left of 0 = degradation", y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig17_sensitivity_slopes.png")


# ============================================================================ M matched multi-tier
def analysis_M(systems, main):
    rows = []
    df = systems[main]
    g = df[df.multi_tier_group.astype(str) == "True"]
    for d in [C.direction_name(*x) for x in C.CORE_DIRECTIONS]:
        h = g[g.direction == d]
        for gid, gg in h.groupby("group_id"):
            if gg.tier.nunique() < 2:
                continue
            lo_t, hi_t = gg.loc[gg.tier.idxmin()], gg.loc[gg.tier.idxmax()]
            rows.append(dict(direction=d, group=gid, tier_low=lo_t.tier, tier_high=hi_t.tier,
                             chrf_low=lo_t.chrf, chrf_high=hi_t.chrf, delta=hi_t.chrf - lo_t.chrf))
    t = pd.DataFrame(rows)
    if len(t):
        summ = t.groupby("direction").agg(n_pairs=("delta", "size"), mean_delta=("delta", "mean"),
                                          share_worse=("delta", lambda x: (x < 0).mean())).reset_index()
        summ["p_wilcoxon"] = [wilcoxon_p(t[t.direction == d].delta) for d in summ.direction]
        to_md(summ, TAB / "M_matched_multitier", ".3f")
        SUMMARY["M_matched"] = summ.round(3).to_dict(orient="records")


# ============================================================================ N dialect distance
def analysis_N(systems, main):
    """RQ17: does quality (and the effect of English) depend on how far Sylheti is from Standard Bangla?"""
    df = systems[main].copy()
    first = df.drop_duplicates("uid").set_index("uid").dialect_distance
    q = pd.qcut(first, 3, labels=["low", "medium", "high"])
    edges = first.quantile([0, 1 / 3, 2 / 3, 1]).round(2).tolist()
    df["dd_bin"] = df.uid.map(q).astype(str)
    rows = []
    for d in ["C1->C6", "C4->C6", "C2->C6", "C3->C6", "C4->C7", "C3->C9"]:
        g = df[df.direction == d]
        rho, p = stats.spearmanr(g.dialect_distance, g.chrf)
        for lv in ["low", "medium", "high"]:
            m, lo, hi = boot_ci(g[g.dd_bin == lv].chrf)
            rows.append(dict(kind="quality", direction=d, dd_bin=lv, n=int((g.dd_bin == lv).sum()), mean=m, lo=lo,
                             hi=hi, rho_dd=rho, p_rho=p))
    for mixed, clean, tgt in [("C4", "C1", "C6"), ("C3", "C2", "C6")]:
        j = paired(df, mixed, clean, tgt)
        j["dd_bin"] = j.uid.map(q).astype(str)
        rho, p = stats.spearmanr(j.dialect_distance, j.delta)
        for lv in ["low", "medium", "high"]:
            g = j[j.dd_bin == lv]
            m, lo, hi = boot_ci(g.delta)
            rows.append(dict(kind="counterfactual delta", direction=f"{mixed} vs {clean} → {tgt}", dd_bin=lv,
                             n=len(g), mean=m, lo=lo, hi=hi, rho_dd=rho, p_rho=p))
    t = pd.DataFrame(rows)
    to_md(t, TAB / "N_dialect_distance", ".3f")
    SUMMARY["N_dialect_distance"] = dict(tercile_edges=edges, rows=t.round(3).to_dict(orient="records"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    ax = axes[0]
    xs = np.arange(3)
    cols = {"C1->C6": (P.NEUTRAL, "o"), "C4->C6": (MIX_C4, "o"), "C2->C6": (P.NEUTRAL, "s"),
            "C3->C6": (MIX_C3, "s")}
    for i, (d, (col, mk)) in enumerate(cols.items()):
        h = t[(t.kind == "quality") & (t.direction == d)]
        off = (i - 1.5) * 0.07
        ax.errorbar(xs + off, h["mean"], yerr=[h["mean"] - h.lo, h.hi - h["mean"]], color=col, marker=mk,
                    lw=2, ms=5.5, elinewidth=1, capsize=0, label=d.replace("->", " → "), markeredgecolor=P.SURFACE)
    ax.set_xticks(xs, [f"low\n≤{edges[1]:.2f}", f"medium\n{edges[1]:.2f}–{edges[2]:.2f}", f"high\n>{edges[2]:.2f}"])
    ax.set_xlabel("dialect distance of the sentence (1 − chrF(C1, C6)/100), terciles")
    ax.set_ylabel("mean sentence chrF++")
    ax.set_title("Quality falls as Sylheti diverges from Standard Bangla", fontsize=10, pad=8)
    ax.legend(fontsize=7.5)
    ax = axes[1]
    for i, (pr, col) in enumerate([("C4 vs C1 → C6", MIX_C4), ("C3 vs C2 → C6", MIX_C3)]):
        h = t[(t.kind == "counterfactual delta") & (t.direction == pr)]
        off = (i - 0.5) * 0.08
        ax.errorbar(xs + off, h["mean"], yerr=[h["mean"] - h.lo, h.hi - h["mean"]], color=col, marker="o", lw=2,
                    ms=5.5, elinewidth=1, capsize=0, label=pr, markeredgecolor=P.SURFACE)
    ax.axhline(0, color=P.INK2, lw=0.9)
    ax.set_xticks(xs, ["low", "medium", "high"])
    ax.set_xlabel("dialect distance tercile")
    ax.set_ylabel("Δ chrF++ (mixed − clean)")
    ax.set_title("Does the English effect depend on dialect distance?", fontsize=10, pad=8)
    ax.legend(fontsize=7.5)
    fig_title(fig, f"Dialect distance and the effect of English ({disp(main)})",
              "terciles of per-sentence distance between Standard Bangla (C1) and Sylheti (C6); 95% bootstrap CI",
              y=1.0)
    fig.tight_layout()
    P.save(fig, FIG / "fig18_dialect_distance.png")


# ============================================================================ main
def pick_main(systems):
    """Main model for single-model analyses = best mean dev chrF++ (model selection never looks at the test set),
    among models trained on all 14 directions (the counterfactual pairs need every clean partner)."""
    best, best_score = None, -1.0
    n_dirs = len(C.EVAL_DIRECTIONS)
    for s, df in systems.items():
        if s.startswith("copy") or df.direction.nunique() < n_dirs:
            continue
        f = C.MODELING_REPORTS / s / "summary.json"
        score = json.loads(f.read_text(encoding="utf-8")).get("best_dev_chrf", 0) if f.exists() else 0
        SUMMARY.setdefault("dev_chrf", {})[s] = score
        if score > best_score:
            best, best_score = s, score
    return best


def main():
    systems, proc = load()
    if not systems:
        raise SystemExit("no metrics found; run result/evaluate.py first")
    main_sys = pick_main(systems)
    MAIN["sys"] = main_sys
    print("systems:", list(systems), "| main:", main_sys)
    SUMMARY["systems"] = {s: disp(s) for s in systems}
    SUMMARY["main_system"] = main_sys
    SUMMARY["n_test"] = int(proc.shape[0])
    analysis_A(systems)
    print("A done")
    analysis_BC(systems)
    print("B/C done")
    analysis_D(systems, main_sys)
    analysis_E(systems)
    print("D/E done")
    analysis_F(systems, main_sys)
    print("F done")
    analysis_G(systems, main_sys)
    print("G done")
    analysis_H(systems, main_sys, proc)
    analysis_I(systems)
    print("H/I done")
    analysis_J(systems, main_sys)
    analysis_K(systems, main_sys)
    analysis_L(systems)
    analysis_M(systems, main_sys)
    analysis_N(systems, main_sys)
    (C.RESULT_DIR / "analysis_summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float,
                                                                   ensure_ascii=False), encoding="utf-8")
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
