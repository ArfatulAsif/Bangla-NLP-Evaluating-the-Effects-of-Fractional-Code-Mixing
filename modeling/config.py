"""Central configuration for the SylMix-9 code-mixing MT pipeline.

Every script (modeling/, inference/, result/) imports paths, view definitions,
translation directions and model settings from here so that the whole pipeline
stays consistent.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- paths
DATA_XLSX = ROOT / "data" / "dataset.xlsx"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "sylmix9_processed.csv"
MODELING_REPORTS = ROOT / "modeling" / "reports"
# Large checkpoints are kept outside the (OneDrive-synced) repo by default.
CKPT_DIR = Path(os.environ.get("CODEMIX_CKPT_DIR", Path.home() / "codemix_checkpoints"))
INFER_DIR = ROOT / "inference"
PRED_DIR = INFER_DIR / "outputs"
RESULT_DIR = ROOT / "result"
FIG_DIR = RESULT_DIR / "figures"
TABLE_DIR = RESULT_DIR / "tables"
METRIC_DIR = RESULT_DIR / "metrics"

SEED = 13

# --------------------------------------------------------------------------- views
# The nine aligned columns of dataset.xlsx (same order in every sheet).
VIEWS = {
    "C1": dict(name="Standard Bangla", short="BN", script="Beng", has_en=False),
    "C2": dict(name="Romanized Bangla", short="BN-Rom", script="Latn", has_en=False),
    "C3": dict(name="Code-mixed Banglish (Latin)", short="BN-Rom+EN", script="Latn", has_en=True),
    "C4": dict(name="Code-mixed Bangla (mixed script)", short="BN+EN", script="Mixed", has_en=True),
    "C5": dict(name="Standard English (silver)", short="EN", script="Latn", has_en=True),
    "C6": dict(name="Sylheti (Bangla script)", short="SYL", script="Beng", has_en=False),
    "C7": dict(name="Code-mixed Sylheti (mixed script)", short="SYL+EN", script="Mixed", has_en=True),
    "C8": dict(name="Romanized Sylheti", short="SYL-Rom", script="Latn", has_en=False),
    "C9": dict(name="Code-mixed Romanized Sylheti", short="SYL-Rom+EN", script="Latn", has_en=True),
}
VIEW_COLS = list(VIEWS)
SHEETS = ["One Word", "Two Word", "Three Word", "Four Word", "Five Word"]

# --------------------------------------------------------------------------- directions
# Multi-view training: every Bangla/English view -> every *compatible* Sylheti view.
# Clean sources (no English) are only paired with clean targets: asking a model to
# invent English insertions is not a natural task.
TRAIN_DIRECTIONS = [
    ("C1", "C6"), ("C1", "C8"),
    ("C2", "C6"), ("C2", "C8"),
    ("C3", "C6"), ("C3", "C7"), ("C3", "C8"), ("C3", "C9"),
    ("C4", "C6"), ("C4", "C7"), ("C4", "C8"), ("C4", "C9"),
    ("C5", "C6"), ("C5", "C8"),
]
EVAL_DIRECTIONS = TRAIN_DIRECTIONS
# reduced direction set for the (slow) byte-level model: core pairs + counterfactual partners
BYT5_DIRECTIONS = [("C1", "C6"), ("C2", "C6"), ("C3", "C6"), ("C4", "C6"),
                   ("C2", "C8"), ("C3", "C8"), ("C3", "C9"), ("C4", "C7")]
CORE_DIRECTIONS = [("C3", "C6"), ("C3", "C8"), ("C3", "C9"), ("C4", "C7"), ("C4", "C6")]
DEV_MONITOR_DIRECTIONS = [("C3", "C6"), ("C4", "C7"), ("C3", "C9"), ("C2", "C8")]

# Counterfactual pairs: (mixed source, clean source with identical content, target).
# The only thing that differs between the two inputs is the English insertion,
# so the per-sentence quality difference is the effect of code-mixing.
COUNTERFACTUAL_PAIRS = [
    ("C3", "C2", "C6"),  # Latin-script source  -> Sylheti (Bangla script)
    ("C3", "C2", "C8"),  # Latin-script source  -> Romanized Sylheti
    ("C4", "C1", "C6"),  # Bangla-script source -> Sylheti (Bangla script)
    ("C4", "C1", "C8"),  # Bangla-script source -> Romanized Sylheti
]

# --------------------------------------------------------------------------- intensity
TIERS = [1, 2, 3, 4, 5]
RATIO_BINS = [  # (low, high] on the English-token ratio of the code-mixed source
    (0.00, 0.20, "1–20%"),
    (0.20, 0.40, "21–40%"),
    (0.40, 0.60, "41–60%"),
    (0.60, 1.01, "60%+"),
]
RATIO_LABELS = [b[2] for b in RATIO_BINS]


def ratio_bin(r: float) -> str:
    for lo, hi, lab in RATIO_BINS:
        if lo < r <= hi:
            return lab
    return RATIO_BINS[0][2] if r <= 0 else RATIO_BINS[-1][2]


def direction_name(src: str, tgt: str) -> str:
    return f"{src}->{tgt}"


def tag_for(src: str, tgt: str) -> str:
    """Control prefix prepended to every source (any-to-any multi-view model)."""
    return f"[{src}->{tgt}]"


# --------------------------------------------------------------------------- models
MODELS = {
    "nllb600m": dict(
        hf_id="facebook/nllb-200-distilled-600M",
        family="nllb",
        display="NLLB-200 600M (LoRA)",
        kind="subword, multilingual",
        lora=True, lora_r=32, lora_alpha=64, lora_dropout=0.05,
        optimizer="adamw", lr=5e-4, weight_decay=0.0,
        # 256k-entry vocabulary -> logits dominate memory on a 4 GB GPU: micro-batch 8 x 2
        batch_size=8, grad_accum=2, max_src_len=100, max_tgt_len=100,
        train_steps=3000, warmup=200, eval_every=500,
        precision="bf16-weights", num_beams=4,
    ),
    "banglat5": dict(
        hf_id="csebuetnlp/banglat5",
        family="t5",
        display="BanglaT5 (full FT)",
        kind="subword, Bangla-specific",
        lora=False,
        optimizer="adafactor", lr=1e-3, weight_decay=0.0,
        batch_size=8, grad_accum=2, max_src_len=136, max_tgt_len=136,
        train_steps=3000, warmup=200, eval_every=500,
        precision="bf16-autocast", num_beams=4,
    ),
    "byt5small": dict(
        hf_id="google/byt5-small",
        family="t5",
        display="ByT5-small (full FT)",
        kind="byte-level, multilingual",
        lora=False,
        optimizer="adafactor", lr=1e-3, weight_decay=0.0,
        # Bangla script costs ~3 bytes/char (p99 ~565 bytes per sentence). Byte-level training
        # runs at ~0.4 it/s on the 4 GB GPU, so ByT5 gets a reduced budget and is trained on
        # the 8 analysis directions only (BYT5_DIRECTIONS).
        batch_size=8, grad_accum=1, max_src_len=512, max_tgt_len=512,
        train_steps=2000, warmup=200, eval_every=500,
        precision="bf16-autocast", num_beams=1, grad_checkpointing=True,
    ),
}
MODEL_ORDER = ["nllb600m", "banglat5", "byt5small"]
BASELINES = {"copy": dict(display="Copy baseline", kind="no model")}

# NLLB language codes chosen by script (NLLB has no Sylheti or romanized-Bangla code).
NLLB_LANG = {"Beng": "ben_Beng", "Mixed": "ben_Beng", "Latn": "eng_Latn"}
