"""Text utilities shared by data curation, modeling and evaluation.

* normalisation (Unicode NFC, whitespace, invisible characters)
* script profiling (Bangla vs Latin letters)
* English-token detection in mixed-script and romanised views
* word-level alignment between parallel views (difflib), used to locate the
  Sylheti words that English insertions replace ("slots")
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter
from typing import Iterable, List, Sequence, Tuple

# ----------------------------------------------------------------------------- basics
_INVISIBLE = dict.fromkeys(map(ord, "​﻿⁠­"), None)
_WS = re.compile(r"\s+")
PUNCT = set("!\"#$%&'()*+,./:;<=>?@[\\]^_`{|}~।॥‘’“”…–—-") | {"।", "॥"}
_EDGE_PUNCT = "".join(sorted(PUNCT - {"-"})) + "-"


def normalize(text) -> str:
    """Canonical form used for training data: NFC, no invisible chars, single spaces."""
    if text is None:
        return ""
    s = str(text)
    if s.lower() == "nan":
        return ""
    s = unicodedata.normalize("NFC", s).translate(_INVISIBLE)
    s = s.replace(" ", " ").replace("‌", "").replace("‍", "")
    return _WS.sub(" ", s).strip()


def normalize_eval(text) -> str:
    """Normalisation applied identically to hypotheses and references before scoring."""
    s = normalize(text)
    s = s.replace("।", " । ").replace("॥", " ॥ ")
    return _WS.sub(" ", s).strip()


def is_bangla_char(c: str) -> bool:
    return "ঀ" <= c <= "৿"


def is_latin_letter(c: str) -> bool:
    return c.isascii() and c.isalpha()


def bangla_fraction(text: str) -> float:
    """Share of letters that are Bangla script (0 = all Latin, 1 = all Bangla)."""
    letters = [c for c in str(text) if is_latin_letter(c) or is_bangla_char(c)]
    if not letters:
        return 0.0
    return sum(is_bangla_char(c) for c in letters) / len(letters)


def has_bangla(text: str) -> bool:
    return any(is_bangla_char(c) for c in str(text))


def has_latin(text: str) -> bool:
    return any(is_latin_letter(c) for c in str(text))


# ----------------------------------------------------------------------------- tokens
def words(text: str) -> List[str]:
    """Whitespace tokens with edge punctuation stripped; punctuation-only tokens dropped."""
    out = []
    for t in normalize(text).split():
        t = t.strip(_EDGE_PUNCT)
        if any(c.isalpha() or is_bangla_char(c) for c in t):
            out.append(t)
    return out


def norm_tok(t: str) -> str:
    return t.lower()


def latin_part(token: str) -> str:
    """'colour-র' -> 'colour', 'physics-এর' -> 'physics', 'Teacher' -> 'teacher'."""
    m = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", token)
    return max(m, key=len).lower() if m else ""


def english_tokens_mixed_script(text: str) -> List[str]:
    """English words in a Bangla-script code-mixed sentence (C4 / C7): any Latin-bearing word."""
    return [latin_part(w) for w in words(text) if has_latin(w) and latin_part(w)]


def match_english_in_latin(text: str, english: Sequence[str]) -> List[bool]:
    """For a Latin-script sentence (C3 / C9) flag which words realise one of the given
    English words (prefix match handles suffixed forms such as 'fatherke', 'physics-er')."""
    eng = [e for e in {e.lower() for e in english} if len(e) >= 2]
    flags = []
    for w in words(text):
        lw = w.lower()
        flags.append(any(lw == e or lw.startswith(e) or (len(e) >= 4 and e in lw) for e in eng))
    return flags


def bag(tokens: Iterable[str]) -> Counter:
    return Counter(norm_tok(t) for t in tokens)


def overlap(a: Counter, b: Counter) -> int:
    return sum((a & b).values())


# ----------------------------------------------------------------------------- code-mixing descriptors
def mixing_profile(lang_flags: Sequence[bool]) -> dict:
    """lang_flags: True for English word, False for Bangla/Sylheti word (sentence order)."""
    n = len(lang_flags)
    n_en = int(sum(lang_flags))
    n_bn = n - n_en
    switches = sum(1 for a, b in zip(lang_flags, lang_flags[1:]) if a != b)
    spans, run = [], 0
    for f in lang_flags:
        if f:
            run += 1
        elif run:
            spans.append(run)
            run = 0
    if run:
        spans.append(run)
    # Code-Mixing Index (Das & Gambäck, 2014) with two languages and no neutral tokens
    cmi = 0.0 if n == 0 or n_en == 0 else 100.0 * (1 - max(n_en, n_bn) / n)
    return dict(
        n_words=n, n_en=n_en, en_ratio=(n_en / n if n else 0.0), n_switch=switches,
        n_spans=len(spans), max_span=max(spans) if spans else 0, cmi=cmi,
        first_pos=(lang_flags.index(True) / max(1, n - 1)) if n_en else float("nan"),
    )


# ----------------------------------------------------------------------------- alignment
def align_slots(mixed: Sequence[str], clean: Sequence[str], mixed_is_en: Sequence[bool]
                ) -> Tuple[List[int], List[int]]:
    """Align a code-mixed view to its clean counterpart (e.g. C7 vs C6).

    Returns (slot_idx, context_idx): indices of `clean` words that are replaced by
    English words in `mixed` (slots), and indices of words shared verbatim (context).
    Words in non-English replace blocks (spelling variation) belong to neither.
    """
    a = [norm_tok(t) for t in mixed]
    b = [norm_tok(t) for t in clean]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    slot, ctx = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            ctx.extend(range(j1, j2))
        elif op in ("replace", "delete", "insert"):
            if any(mixed_is_en[i] for i in range(i1, i2)):
                slot.extend(range(j1, j2))
    return slot, ctx


def chrf_pair(a: str, b: str) -> float:
    """Sentence chrF (no word n-grams) between two strings, 0-100."""
    from sacrebleu.metrics import CHRF
    return CHRF().sentence_score(normalize_eval(a), [normalize_eval(b)]).score
