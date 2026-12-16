# Anchor or Noise? Measuring Fractional English Code-Mixing in Bangla → Sylheti Machine Translation with Within-Sentence Counterfactuals

*Research paper. Every number, table and figure is produced by the code in this repository; tables are pasted in by `result/build_readme.py`.*

---

## Abstract

Sylheti speakers read and write online in Standard Bangla, in romanized Bangla and in Bangla–English code-mixed text. No study has measured how the English inside a source sentence affects machine translation into Sylheti.

**Data.** We curate **SylMix-9**: 4,791 sentences, each aligned across nine views (Standard, romanized, code-mixed and English Bangla, plus Bangla-script, code-mixed, romanized and code-mixed-romanized Sylheti). English mixing is controlled at 1–5 words per sentence and spread over four ratio bins (1–20%, 21–40%, 41–60%, 60%+).

**Models.** We fine-tune three state-of-the-art Bangla-capable models as any-to-any multi-view translators on a single 4 GB GPU: NLLB-200 600M with LoRA, BanglaT5 and ByT5-small. We analyse 955 held-out sentences by word count, by ratio bin, and pooled.

**Method.** Every sentence exists both with and without English, so we estimate the effect of English **within each sentence**. We split it into a **direct** effect on the switched words and a **spillover** effect on their context.

**Findings.**

1. Raw per-word-count curves are confounded by differences between the dataset's tier sheets, which a clean-source control exposes.
2. Against that control, English in a Bangla-script source acts as **noise**. For the subword models it costs 9 chrF++ on average, rising from 5 to 21 points as the English ratio grows from 1–20% to 60%+.
3. The cost falls almost entirely on the **switched words** (−22 pp recall), with no spillover onto the context (±1.4 pp). It is largest where the clean source could simply have been copied.
4. English acts as an **anchor** only for the multilingual model, and only against noisy romanized Bangla at low mixing.
5. Into romanized Sylheti, models leave 25–40% of English words untranslated.
6. English does **not** push outputs back to Standard Bangla.
7. The byte-level model (ByT5) is the best model wherever the task is copy-and-edit, but English costs it three times as much (−29 chrF++), because it cannot translate English words into Bangla script.
8. Count and ratio are nearly interchangeable predictors of the penalty.

**Keywords:** code-mixing, Sylheti, Bangla, dialect machine translation, romanization, counterfactual evaluation, low-resource NLP.

---

## Contents

1. [Introduction](#1-introduction): motivation, problem, research goals and objectives, research questions and hypotheses, contributions
2. [Literature Review](#2-literature-review)
3. [Methodology](#3-methodology): dataset, data curation, mixing measures, splits, models, metrics, analysis design, result preparation
4. [Results](#4-results): by word count, by ratio bin, jointly, the anchor-vs-noise test, direct vs spillover, and more
5. [Discussion](#5-discussion)
6. [Conclusion and future work](#6-conclusion-and-future-work)
7. [Limitations](#7-limitations) · 8. [Ethics](#8-ethics-and-data-statement) · 9. [Reproducibility](#9-reproducibility) · [References](#references) · [Appendix A: novelty assessment](#appendix-a-novelty-assessment)

---

## 1. Introduction

### 1.1 Motivation

Sylheti is the language of north-eastern Bangladesh, the Barak Valley of India and a large diaspora in the United Kingdom. Its speakers usually read and write **Standard Bangla**, which differs from Sylheti in its pronouns, verb endings, case markers and much of its everyday vocabulary. Sylheti has no standard orthography of its own. It is written in Bangla script, in Latin script, or in a mix of both.

Online, the input such a system would have to translate is rarely clean Standard Bangla. Bangla speakers routinely insert English words (*"আমি আজকে meeting এ যাব"*), and they often write the whole sentence in Latin script (*"ami ajke meeting e jabo"*). A machine-translation (MT) system that turns everyday Bangla into Sylheti must therefore handle **two kinds of variation at once**: English words inserted into the source, and the choice of script. Nobody has measured how much the amount of English matters, or whether it helps or hurts.

### 1.2 Problem statement

Prior work on Bangla dialects translates *clean* Standard Bangla, mostly *into* Standard Bangla. Prior work on Bangla–English code-mixing classifies text (sentiment, hate speech, sarcasm) rather than translating it (§2). Two practical questions are therefore open:

1. **How does translation quality into Sylheti change as more of the source is English?** This can be measured as the number of English words or as their share of the sentence.
2. **Does an English word act as an *anchor***, a stable and unambiguous token that helps the model, **or as *noise*** that the model must translate on top of everything else?

The second question cannot be answered by comparing sentences with more and less English, because they also differ in length, topic, difficulty and, as we show, even in how their references were written. It needs the **same sentence** with and without English.

### 1.3 Research goals

We adopt the goals of the project blueprint (`research/`) and scale them to a single-GPU budget:

| Goal | Description |
|---|---|
| **G1** Word-count grading (primary) | Quantify translation quality into Sylheti at 1, 2, 3, 4 and 5 English words, separately and pooled. |
| **G2** Ratio-bin grading | Repeat the analysis by English-token ratio (1–20%, 21–40%, 41–60%, 60%+), and separate the effect of the ratio from the effect of the count. |
| **G3** Representation sensitivity | Find which source and target script/mixing combinations are easiest and hardest. |
| **G4** Anchor or noise | Test, sentence by sentence, whether English tokens help or hurt, where the effect acts, and for which kinds of words. |
| **G5** Modeling | Fine-tune state-of-the-art Bangla-capable seq2seq models as multi-view translators, without ablations or extra compute. |
| **G6** Evaluation validity | Check whether automatic metrics stay consistent as mixing grows, and whether models produce Sylheti or fall back to Standard Bangla. |

### 1.4 Objectives

1. **Data.** Curate the nine-view SylMix-9 workbook into an audited, aligned corpus with mixing descriptors for every sentence (word count, ratio, switch structure, POS, loanword status, dialect distance).
2. **Models.** Train NLLB-200 (600M, LoRA), BanglaT5 and ByT5-small as single any-to-any models over 14 view-to-view directions.
3. **Evaluation.** Translate a 955-sentence held-out test set in every direction and score it with chrF++, BLEU, a semantic metric and task-specific metrics: English handling, dialect fidelity, slot and context recall, and an error taxonomy.
4. **Analysis.** Report every result by word count (1–5), by ratio bin and pooled. Run a within-sentence counterfactual anchor-vs-noise test, decompose it into direct and spillover effects, and test count against ratio.
5. **Reproducibility.** Generate every table and figure from code.

### 1.5 Research questions and hypotheses

We address the following questions from the blueprint (its numbering is kept):

- **RQ1** How does the number of English words (1–5) affect translation quality into Sylheti?
- **RQ2** How do ratio bins affect quality, and does the ratio explain variance beyond the word count once length is controlled?
- **RQ3** Is there a sweet spot or tipping point where extra English stops helping and starts hurting?
- **RQ4** Do English tokens act as anchors? For the same sentence, how does Banglish (C3) compare with fully romanized Bangla (C2), and code-mixed Bangla (C4) with Standard Bangla (C1)?
- **RQ5–RQ7** Do the word class of the English token, contiguous spans versus scattered switches, and established loanwords versus fresh switches change the effect?
- **RQ8** Which source and target script combinations are easiest?
- **RQ9** Should the output keep English? We compare targets without English (C6, C8) with targets that keep it (C7, C9).
- **RQ16** Do the automatic metrics agree with each other at different mixing levels?
- **RQ17** Do models produce Sylheti, or copy Standard Bangla? Does quality depend on the dialect distance between C1 and C6?
- **RQ18** Which error types dominate, and how does their distribution shift with mixing intensity?

RQ10–RQ15 need noise injection, ablations, pivoting, LLM prompting or data-size sweeps, which this study's compute budget excludes. They are left to future work (§6).

The blueprint's hypotheses that this design can test are:

- **H1 (inverted U).** Quality rises from 1 to about 2–3 English words (anchoring) and falls at 4–5 (noise).
- **H2.** The ratio explains more variance than the raw count, and 60%+ sentences are the hardest regardless of count.
- **H3.** Banglish (C3) beats fully romanized Bangla (C2) as a source for the same sentence, because English tokens are stable while romanization is noisy.
- **H4.** Nouns help as anchors. Verbs and discourse markers hurt.
- **H5.** Byte-level models handle romanized targets best, and subword multilingual models handle Bangla-script targets best.
- **H7** (automatic part only). Metric agreement weakens on Sylheti as mixing grows. Human judgments are out of scope.

### 1.6 Contributions

1. **A curated, audited release of SylMix-9.**
   - 4,791 sentences, each aligned across nine views (Standard, romanized, code-mixed and English Bangla; four Sylheti views).
   - English mixing is controlled in five word-count tiers and spread over four ratio bins.
   - Every curation decision is logged.
2. **The first benchmark of code-mixed Bangla → Sylheti MT**, with three state-of-the-art backbones trained as any-to-any multi-view translators on a 4 GB GPU.
3. **A within-sentence counterfactual test of "anchor or noise".** Because every sentence exists with and without English, the effect of English can be measured on the same sentence, model and reference. Sentence difficulty, length and reference style cancel out.
4. **A decomposition of that effect** into a **direct** part, on the words English replaced, and a **spillover** part, on the surrounding Sylheti words. It is complemented by tier-adjusted breakdowns by word class, loanword status, span structure and position.
5. **A methodological warning for graded code-mixing datasets.** Word-count tiers that were built as separate sheets differ in more than their English. A clean-source control shows that raw per-tier curves partly measure *which sheet* a sentence came from. Ratio bins and within-sentence differences do not have this problem.

---

## 2. Literature Review

### 2.1 Resources for Bangla regional dialects

Work on Bangla dialects has grown quickly, but almost all of it translates or classifies *towards* Standard Bangla, and none of it controls English mixing (Table 1).

**Table 1.** Closest dialect resources. Figures are as reported in the source papers listed in `research/List of Source Papers.pdf`.

| Resource | Scale / coverage | Sylheti | Views | English-mixing control |
|---|---|---|---|---|
| Kothon (2026) | 9,300 Sylheti–Standard pairs (+ Chittagonian) | yes | Bangla script | no |
| Sylheti–Standard corpus (Prama & Oni, 2026) | 5,002 pairs | yes | Bangla script | no |
| ONUBAD (2025) | 980 sentences per dialect (Sylheti, Chittagong, Barisal) | yes | Bangla script | no |
| BhashaBodh (2025) | 980 per dialect, with romanised forms | yes | Bangla + romanised | no |
| Vashantor (2023) | 2,500 per dialect, 5 regions | partly | Bangla script | no |
| BanglaDial (2025) | 60,729 entries, 11 dialects | partly | Bangla script | no |
| BD-Dialect (2026) | 950 aligned entries, 5 dialects | no | Bangla script | no |
| ChatgaiyyaAlap (2025) | 4,012 Chittagonian pairs | no | Bangla script | no |
| ChakmaBridge (2025) | 807 sentences, 5-way aligned | no (Chakma) | multi-script | no |
| **SylMix-9 (this work)** | **4,791 curated sentences × 9 views** | **yes** | **Bangla, romanised, mixed-script, English** | **yes: 1–5 words, 4 ratio bins** |

Kothon is larger than SylMix-9 and the Sylheti–Standard corpus is about the same size, so the contribution of SylMix-9 is **not scale**. It is **alignment depth** (nine views of every sentence) and **controlled, graded English mixing**. Modeling work on these resources ranges from LSTM / Bi-LSTM seq2seq systems for Sylheti→Bangla to Transformer models for Standard Bengali→Sylheti and poly-dialectal NMT, plus cross-dialect distance measures (*Quantifying Linguistic Variation in Bangla through Dialect-to-Dialect Translation Metrics*).

### 2.2 Bangla–English code-mixing and romanization

Code-mixed Bangla research centres on **classification**:
- sentiment (BnSentMix, BE-CodeMix-3, SentMix-3L, transformer and data-augmentation studies)
- emotion (*Bengali & Banglish*)
- offensive language and hate speech
- political counter-speech (PolCSBD)
- sarcasm (MixSarc)
- register (Shadhu-Cholito across scripts)

Mixed-Distil-BERT pre-trains for Bangla–English–Hindi code-mixing, and BanglaTLit benchmarks back-transliteration of romanised Bangla. All of this concerns **Standard** Bangla. Outside Bangla, code-mixed MT and benchmarking have a longer history, e.g. Hinglish–English parallel data (PHINC; Srivastava & Singh, 2020) and the code-switching benchmarks LinCE (Aguilar et al., 2020) and GLUECoS (Khanuja et al., 2020). Code-mixing has also been *measured*:
- the Code-Mixing Index (Gambäck & Das, 2014), which we compute
- the Matrix Language Frame (Myers-Scotton, 1993)
- the Equivalence Constraint (Poplack, 1980)

None of this work studies what happens when the **target** is a low-resource dialect, or how translation quality responds to a *dose* of English.

### 2.3 Models for low-resource and dialect MT

Massively multilingual models such as **NLLB-200** (NLLB Team, 2022) are the usual starting point for low-resource MT. **BanglaT5** (Bhattacharjee et al., 2023) is the strongest Bangla-specific seq2seq model. **ByT5** (Xue et al., 2022) removes the vocabulary entirely and is argued to be robust to noisy spelling. Parameter-efficient fine-tuning (**LoRA**; Hu et al., 2022) makes multi-hundred-million-parameter models trainable on small data and small GPUs. For dialects, LLM prompting has been benchmarked:
- *Meaning Over Morphology*: a multi-metric benchmark of LLMs for Bangla dialect translation
- BanglaCHQ-Prantik: human–LLM benchmarks for Sylheti and Chittagonian
- the Sylheti-CAP framework: structured prompting with dictionary injection

Systematic reviews of low-resource NMT, LLM-based MT and code-mixed translation (2018–2025) repeatedly flag non-standard orthography, romanization ambiguity and code-switched tokens as open problems. No study has tested how these models behave under *graded* English mixing into a dialect.

### 2.4 Evaluating dialect MT

Exact-match metrics penalize legitimate regional variants. *Meaning Over Morphology* therefore recommends semantic metrics, and *When LLMs Struggle* studies reference-less evaluation for low-resource languages. Embedding metrics such as COMET (Rei et al., 2020) and LaBSE similarity (Feng et al., 2022) rely on encoders that were never trained on Sylheti or romanised text, so their validity here is itself a question. We use **chrF++** (Popović, 2017) as the primary metric because character n-grams tolerate the spelling variation of a language without a standard orthography. We report **BLEU** (Papineni et al., 2002; sacreBLEU, Post, 2018) for comparability, and test the semantic metric directly (§4.12). COMET was not run: it needs a large encoder that does not fit our compute budget alongside training, and it shares the same validity question.

### 2.5 Gap and novelty assessment

An evaluation report in `research/` judged the proposal "categorically original" and credited it with a corpus of over 20,000 sentences. After reading the data and literature we hold a more careful position:

* **Scale is not the novelty.** The curated corpus has 4,791 sentences, below Kothon (9,300) and on par with the Sylheti–Standard corpus (5,002). The figure of 20,000+ in the evaluation report should not be used.
* **What is new, to the best of our knowledge:**
  1. Sylheti as the *generated* target of code-mixed input.
  2. *Graded, balanced* English mixing (1–5 words; four ratio bins) as a controlled variable, not an accident of scraping.
  3. *Nine aligned views* per sentence, including code-mixed and romanised Sylheti.
  4. The analysis this alignment enables and that no prior study can run: a **within-sentence counterfactual** estimate of the effect of English, decomposed into a **direct effect** on the switched words and a **spillover effect** on their context.
* The dataset was manually curated and *controlled*, not synthetic. The evaluation report's description of it as "synthetic" is inaccurate.

## 3. Methodology

![Pipeline](../modeling/reports/pipeline_diagram.png)

**Figure 1.** The pipeline. Every box is a script, and `run_pipeline.py` runs them all in order.

### 3.1 The SylMix-9 dataset

Five team members collected sentences from novels, PDFs, Wikipedia, and YouTube and Facebook comments. Three members produced the code-mixed and romanised Bangla views. Two native Sylheti speakers translated and verified the Sylheti views. The English view was produced with Google Translate and is treated as **silver**. The workbook has one sheet per tier (One Word … Five Word), each with 1,000 rows and nine aligned columns:

**Table 2.** The nine views of SylMix-9.

| ID | View | Script | English | Example (tier 1, "math") |
|---|---|---|---|---|
| C1 | Standard Bangla | Bangla | no | তুমি আমাকে আজকে গণিত পড়াতে পারবে না |
| C2 | Romanized Bangla | Latin | no | Tumi amake ajke gonit porate parbe na |
| C3 | Code-mixed Banglish | Latin | yes | tumi amake ajke math porate parbe na |
| C4 | Code-mixed Bangla | mixed | yes | তুমি আমাকে আজকে math পড়াতে পারবে না |
| C5 | Standard English (silver) | Latin | all | You won't be able to teach me mathematics today. |
| C6 | Sylheti | Bangla | no | তুমি আমারে আইজ গণিত ফড়াইতে ফারতায় নায় |
| C7 | Code-mixed Sylheti | mixed | yes | তুমি আমারে আইজ math ফড়াইতে ফারতায় নায় |
| C8 | Romanized Sylheti | Latin | no | Tumi amare aiz gonit foraita fartay nay |
| C9 | Code-mixed Romanized Sylheti | Latin | yes | Tumi amare aiz math foraita fartay nay |

### 3.2 Data curation

A curation script (`modeling/data_prep.py`) audits and repairs the workbook. Thresholds were set by inspecting the score distributions.

1. **Normalization**: Unicode NFC, removal of invisible characters, line breaks and repeated spaces collapsed.
2. **Column repair**: **272 rows** had code-mixed Sylheti in Bangla script (C7) and in Latin script (C9) swapped; they were swapped back.
3. **Alignment validation** between views that must share content:
   - LaBSE cosine similarity for C1–C4, C1–C5, C1–C6 and C6–C7. Being semantic, it is robust to dialect rewriting.
   - Recall of the non-English words of C7 in C6 and of C9 in C8.

   Surface overlap turned out to be unreliable: short, fully rewritten Sylheti sentences score near zero (e.g. কী মনে হচ্ছে? → কিতা মনো অর?, chrF 4) although they are correct. LaBSE < 0.30 isolates a contiguous block of about 100 tier-5 rows whose Sylheti columns belong to other sentences, while correct heavy rewrites score at least 0.35.
4. **Garbled text**: cells containing other scripts (Devanagari, Thai, Gurmukhi, Arabic) or legacy-font debris (†, ±).
5. **Duplicates**: exact duplicates within a tier.

In total **209 rows (4.2%) were excluded** and **4,791 kept**. The measured number of English words in C4 equals the sheet's tier for **99.8%** of kept sentences, which confirms that the tiers are what they claim to be.

### 3.3 Measuring mixing intensity

English words are identified unambiguously in the mixed-script view C4 as words containing Latin letters. For the romanised view C3 they are matched against the C4 list, with prefix matching to handle suffixed forms like *fatherke* and *physics-er*. For every sentence we compute:

* **word count** *k* (tier 1–5) and **English-token ratio** *r* = English words / words;
* **ratio bin**: 1–20%, 21–40%, 41–60%, 60%+;
* switch points, number of contiguous English spans, longest span, the Code-Mixing Index, and the relative position of the first English word;
* approximate **part of speech** of each English word, tagged with NLTK within its span;
* **loanword status**: an English word that also appears (fuzzy match ≥ 80) in the *clean* romanised view C2 is already an established borrowing, because the annotators kept it even without code-mixing;
* **dialect distance** DD = 1 − chrF(C1, C6)/100: how far the Sylheti reference is from its Standard Bangla source, per sentence.

Count and ratio are coupled through sentence length (*r = k/n*). Tier-1 sentences almost never exceed 40%, and tier-5 sentences spread over all bins (Figure 2). The design is therefore analysed both ways and jointly.

![Tier × ratio cell sizes](../modeling/reports/data/data_tier_ratio_crosstab.png)

**Figure 2.** Number of curated sentences in each word-count tier × ratio-bin cell.

The tiers also differ in how far their Sylheti references are from Standard Bangla (Figure 3). This difference turns out to drive the raw per-tier curves (§4.3).

![Dialect distance by tier](../modeling/reports/data/data_dialect_distance_by_tier.png)

**Figure 3.** Dialect distance (1 − chrF(C1, C6)/100) by word-count tier.

### 3.4 Splits

Each base sentence (normalized C1) forms a group, because 324 curated rows share their base sentence with a row in another tier. With grouped stratification by tier × ratio bin, the data splits into **3,590 train / 246 dev / 955 test** sentences, with 173–219 test sentences per tier.

### 3.5 Models

**Task formulation.** Each backbone is trained as a single *any-to-any multi-view* translator. The source is prefixed with a control tag naming the source and target views, e.g. `[C3->C6] tumi amake ajke math porate parbe na`. There are 14 training directions:
- C1, C2 → C6, C8
- C3, C4 → C6, C7, C8, C9
- C5 → C6, C8

Clean sources are not asked to produce code-mixed targets. One model per backbone keeps compute low and, crucially, lets the **same model** translate the **same sentence** with and without English.

**Backbones** (chosen as state-of-the-art models that cover Bangla):
- **NLLB-200 distilled 600M**: multilingual subword model with LoRA, r = 32 on all attention and feed-forward projections (17.3M of 632M parameters trained)
- **BanglaT5**: Bangla-specific subword T5-base, 248M parameters, full fine-tuning
- **ByT5-small**: byte-level, 300M parameters, full fine-tuning on the 8 directions used in the analysis, with a reduced budget because byte sequences for Bangla script are about 3× longer

A **copy baseline** outputs the source unchanged. Because Sylheti in Bangla script is close to Standard Bangla, this baseline is strong on same-script directions.

**Training.**
- Optimizers: AdamW (LoRA) or Adafactor (T5 models), 200 warm-up steps, linear decay.
- Effective batch 16 (8 for ByT5), length-grouped batches, bf16 mixed precision.
- 3,000 optimizer steps (2,000 for ByT5).
- The checkpoint with the best dev chrF++ is kept.

Everything ran on one 4 GB laptop GPU (RTX 3050). No ablations or seed sweeps were run, following the compute budget of this study.

**Inference.** Beam search of 4 for subword models, greedy decoding for ByT5. The 955 test sentences are translated in all 14 directions (8 for ByT5).

### 3.6 Evaluation metrics

* **chrF++** (primary; sacreBLEU, word n-gram order 2): sentence-level for all intensity analyses, corpus-level for leaderboards. **BLEU** for comparability.
* **LaBSE similarity**: cosine of hypothesis and reference embeddings × 100. Exploratory; see §4.12.
* **English handling**:
  - *untranslated-English rate* (UER): source English words left (in Latin script) in a C6/C8 output that the reference does not contain. English rendered in Bangla script is not counted, because it is often a legitimate borrowing;
  - *English retention rate* (ETR): reference English words reproduced in a C7/C9 output.
* **Dialect fidelity** (targets C6/C8):
  - *dialect-marker recall*: share of reference words that are Sylheti-specific (in C6 but not in C1) reproduced in the output, excluding English slots;
  - *Standard-Bangla leakage*: share of standard-only forms (in C1 but not in C6) that appear in the output. Only forms visible in **both** the clean and the mixed source are counted, so the two conditions are compared fairly;
  - *identity collapse*: output identical to Standard Bangla.
* **Slot vs context recall**: C7 is aligned to C6 (and C9 to C8) with a word-level diff. Sylheti words whose position is taken by English in the code-mixed reference are **slots**; words shared verbatim are **context**. Recall of each in the output is computed separately.
* **Automatic error taxonomy** (multi-label): untranslated English, over-translated English, Standard-Bangla leakage, missed dialect markers (< 50%), wrong script, omission (length < 0.75 × reference), addition (> 1.33 ×), spelling drift (≥ 20% of output words are near-misses of reference words), exact match.

### 3.7 Analysis design

**Word count and ratio.** For every model and direction we report mean sentence chrF++ with 95% bootstrap CIs (2,000 resamples):
- per tier (1–5) and per ratio bin, each with a pooled "All" estimate;
- as a continuous LOWESS dose–response curve;
- as a tier × ratio heat map.

Trends are tested with Spearman's ρ, Holm-corrected. Every intensity curve is drawn next to a **clean-source control**: the same sentences translated from their clean counterpart (C1 for C4, C2 for C3), grouped by the intensity of their code-mixed version. The control contains no English, so wherever it moves together with the code-mixed curve, the movement is not caused by English. This control turned out to matter (§4.3).

**Count vs ratio (RQ2).** OLS models regress an outcome on controls plus count, ratio, or both, with standard errors cluster-robust by base sentence. We compare the unique ΔR² of each predictor and the AIC (a difference of 2 or less counts as a tie). Two outcomes are used:
- absolute sentence chrF++, controlling for log length and dialect distance;
- the within-sentence counterfactual Δ defined below, controlling for log length and dialect distance. This is the cleaner test.

"Iso-count" correlations (ratio varying within a tier) and "iso-ratio" correlations (count varying within a bin) separate the two predictors further.

**Counterfactual anchor-vs-noise test (RQ4).** Each test sentence exists in a code-mixed and a clean version with identical content and the same reference. For a model *f*, a target view *t*, a mixed source *m* and its clean partner *c*:

  Δᵢ = chrF++( f(mᵢ → t), refᵢ ) − chrF++( f(cᵢ → t), refᵢ )

Δ > 0 means English acts as an **anchor**, and Δ < 0 means it acts as **noise**. Because each sentence is its own control, sentence difficulty, length and dialect distance cancel out. We use four partner pairs:
- C3 vs C2 → C6
- C3 vs C2 → C8
- C4 vs C1 → C6
- C4 vs C1 → C8

We report mean Δ with bootstrap CIs, Wilcoxon signed-rank tests (Holm-corrected within each family), and the share of sentences helped vs hurt, by tier, by ratio bin and pooled. The **English continuum** places the clean source (0% English), the five tiers (at their measured mean ratio) and the full-English source C5 (100%) on one axis.

**Direct vs spillover decomposition.** Applying the same paired difference to slot recall and context recall separates two effects:
- the **direct** effect, on the words that English replaced;
- the **spillover** effect, on the surrounding Sylheti words.

The sentence-level Δ is further broken down by:
- the POS of the English words (only nouns / includes adjective or adverb / includes a verb / function words);
- loanword vs fresh switch;
- one contiguous span vs scattered switches;
- the position of the first English word.

Because these properties are correlated with the tier (single-noun sentences are mostly tier 1), each level is reported **tier-standardized**: a g-computation on Δ ~ level + tier fixed effects gives the mean Δ that would be observed if every sentence had that level, with a bootstrap CI.

**Dialect distance as a moderator (RQ17).** Quality and Δ are compared across terciles of the per-sentence dialect distance.

**Robustness.** The *mixing-sensitivity slope* is the OLS slope of chrF++ per +10 percentage points of English ratio, and per extra English word, both length-adjusted with cluster-robust CIs. It is computed for each model and direction. All counterfactual and decomposition analyses are run for every model that was trained on the directions involved (ByT5 lacks C1 → C8 and C4 → C8, so it has no C4 vs C1 → C8 pair).

**Main model.** Single-model analyses (heat maps, token types, dialect fidelity, error taxonomy) use one main model, chosen before looking at the test set: the model trained on all 14 directions with the best mean dev chrF++.

### 3.8 Result preparation and reproducibility

Every number and figure in this paper is produced by code:

`data_prep.py → train.py → predict_test.py → evaluate.py → analysis.py`

`run_pipeline.py` runs the whole chain. Random seeds are fixed (seed 13), and the curated data, splits, predictions and sentence-level metrics are saved as CSV files.

---

## 4. Results

All figures and tables are generated by `result/analysis.py`, and the tables are pasted into this page by `result/build_readme.py`. The complete set, with confidence intervals for every model, is in [`result/README.md`](../result/README.md).

Unless noted, numbers are for the **main model, BanglaT5**. It had the best dev chrF++ among the models trained on all 14 directions, and it was selected before the test set was scored. CIs are 95% bootstrap intervals. Δ always means *code-mixed source minus clean source, for the same sentence, model and reference*.

### 4.1 Training

**Table 3.** Training summary (from `modeling/reports/*/summary.json`).

{{training_table}}

All runs fit on one 4 GB laptop GPU, with brief spills into shared memory. Training curves and a model comparison are in [`modeling/reports/`](../modeling/reports/).

### 4.2 Overall quality per direction (RQ8)

![Corpus chrF++ per direction](../result/figures/fig01_leaderboard.png)

**Figure 4.** Corpus chrF++ per direction and model on the 955-sentence test set.

**Table 4.** Corpus chrF++ (– = direction not trained).

{{table:A_leaderboard_chrf}}

Fine-tuning beats the copy baseline everywhere. The gains are largest where the script changes (e.g. C3 → C6: 0.6 → 59.9). Three patterns stand out:

1. **Mixed-script code-mixed Bangla → code-mixed Sylheti (C4 → C7) is the easiest direction** (83–85), followed by Standard Bangla → Sylheti (C1 → C6, 79–81).
2. **Romanized Sylheti (C8) is the hardest target.** From Bangla-script sources it trails C6 by 23–25 points, because romanized Sylheti has no standard spelling.
3. **An English-only source (C5) is the worst** (41–44 into C6), even though English is the language the models know best. The Bangla part of a code-mixed sentence is what carries its translation.
4. **The byte-level model splits the directions in two.**
   - ByT5 is the best model on every direction that is mostly copy-and-edit: C1 → C6 (81.4), C2 → C6 (64.4), C2 → C8 (67.8), C3 → C9 (74.1) and C4 → C7 (84.8).
   - It is by far the worst where English must be translated into Bangla script: C3 → C6 (45.6) and C4 → C6 (55.0), against 58–72 for the subword models.

![Source × target](../result/figures/fig02_source_target_heatmap.png)

**Figure 5.** Corpus chrF++ for every source × target view pair (one panel per model).

### 4.3 Word-count tiers are confounded with the sheet they come from (RQ1)

![Quality by word count](../result/figures/fig03_quality_by_wordcount.png)

**Figure 6.** Mean sentence chrF++ by number of English words (1–5) and pooled ("All"), with 95% CIs. Dashed line: the same sentences translated from their clean source (no English) by the main model.

**Table 5.** Main model, mean sentence chrF++ by word-count tier.

{{table:B_wordcount_main_model}}

Read naively, Figure 6 suggests that quality *rises* from 1 to 4 English words in almost every direction. The dashed lines show why this is misleading. They are the **same sentences translated from their clean source**, which contains no English, and they rise just as much: C1 → C6 scores 68.6 / 65.3 / 83.1 / 85.4 / 78.8 across tiers 1–5.

The five sheets differ in more than their English:

- Tier-1 Sylheti references are much further from Standard Bangla (dialect distance 0.45) than tier-3–5 references (about 0.22; Figure 3).
- The sheets also differ in sentence length (`modeling/reports/data/data_length_by_tier.png`).

Any analysis that compares the tiers of a graded code-mixing dataset directly would read these sheet differences as a mixing effect.

### 4.4 Ratio bins give a clean dose–response (RQ2, RQ3)

![Quality by ratio bin](../result/figures/fig04_quality_by_ratio_bin.png)

**Figure 7.** Mean sentence chrF++ by English-token ratio bin and pooled, with the clean-source control dashed.

**Table 6.** Main model, mean sentence chrF++ by ratio bin.

{{table:C_ratio_main_model}}

Ratio bins cut across sheets, and the clean control is flat across them (C1 → C6: 76.4 / 76.7 / 76.8 / 78.7). Against this flat control:

- **Quality falls monotonically for targets that must translate the English** (C6, C8). For example, C4 → C6 goes 71.7 → 67.9 → 58.1 → 57.5, and C3 → C8 goes 54.8 → 33.7.
- **Quality rises monotonically for targets that keep the English** (C7, C9). For example, C4 → C7 goes 78.2 → 91.0, because more of the reference is simply copied.

The continuous LOWESS curves (Figure 8) show an apparent peak near 20%. The clean control shares it, so it is a property of the sentences, not of English. **There is no sweet spot and no tipping point at which English starts to help (RQ3; H1 not supported).**

![Dose–response](../result/figures/fig05_ratio_dose_response.png)

**Figure 8.** LOWESS dose–response of sentence chrF++ on the continuous English ratio, with the clean-source control dashed.

### 4.5 Joint view: count and ratio together

![Tier × ratio Δ](../result/figures/fig06b_tier_x_ratio_delta.png)

**Figure 9.** Within-sentence Δ (mixed − clean) for each word-count tier × ratio-bin cell, main model.

Holding the tier fixed, the penalty grows with the ratio. For C4 vs C1 → C6 in tier 4 it goes −9.0, −12.4, −24.1 and −35.3 across the four bins. Holding the ratio bin fixed, tiers 3–5 are worse than tiers 1–2: in the 1–20% bin the values are −3.0, −1.5, −6.4, −9.0 and −7.6. Both the share and the number of English words matter, which §4.10 quantifies.

### 4.6 Anchor or noise? The within-sentence counterfactual (RQ4, H3)

![Counterfactual by ratio](../result/figures/fig09_anchor_noise_by_ratio.png)

**Figure 10.** Δ chrF++ (mixed − clean source, same sentence) by ratio bin, all models. Bars above zero mean English acts as an anchor, bars below zero mean it acts as noise.

![Counterfactual by word count](../result/figures/fig08_anchor_noise_by_wordcount.png)

**Figure 11.** The same test by number of English words.

**Table 7.** Main model, Δ chrF++ by ratio bin (mean [95% CI]). ▲ / ▼: Holm-corrected Wilcoxon p < 0.05, English helps / hurts.

{{table:F_summary_ratio}}

**Table 8.** Main model, Δ chrF++ by word-count tier.

{{table:F_summary_wordcount}}

**Table 9.** Pooled Δ chrF++ for every model.

{{table:F_summary_pooled_all_models}}

1. **Bangla-script code-mixed source (C4 vs C1): noise.** In both subword models the code-mixed source loses about 9 chrF++ into C6, and in ByT5 it loses 29.
   - The loss grows with the ratio, from −4.7 at 1–20% to −21 at 60%+.
   - English hurts most sentences in every bin, from 52% to 76% of them.
   - By word count it is small in tiers 1–2 (−3.8, −0.2) and large in tiers 3–5 (−12 to −16). This again partly reflects the sheets: tiers 3–5 have Sylheti references closer to Standard Bangla, so the clean source gives away more (§4.8).
2. **Romanized Sylheti target (→ C8): strong noise** (−8 to −21). The models copy Latin-script English into Latin-script output (§4.9).
3. **Banglish vs romanized Bangla into Bangla-script Sylheti (C3 vs C2 → C6): an anchor only for the multilingual model.**
   - NLLB gains +1.5 overall and +5 to +6 at tiers 1–2.
   - BanglaT5 shows no pooled effect (−0.5, n.s.). It has one anchor cell at tier 2 (+5.5) and one noise cell at tier 4 (−3.9).
   - ByT5 is hurt badly (−20.8), at every tier and in every bin, and the loss grows from −13 at 1–20% to −39 at 60%+. Its weak point is translating English into Bangla script (§4.13).

   H3 is therefore **model-dependent**. A stable English token helps only a model that knows English well, only against the noise of romanization, and mainly at low mixing.

![English continuum](../result/figures/fig10_english_continuum.png)

**Figure 12.** The English continuum: chrF++ into C6 and C8 from the clean source (0% English), each tier (at its measured mean ratio) and the all-English source C5 (100%).

The continuum (Figure 12) puts the effect in proportion. Into C6, a source with 1–5 English words loses about 9 points on average, while the all-English source loses about 39.

### 4.7 The effect is direct, not spillover

![Direct vs spillover, ratio](../result/figures/fig11b_direct_vs_spillover_ratio.png)

**Figure 13.** Δ recall (pp) of the reference words that English replaced (direct, slot) and of the surrounding context words (spillover), by ratio bin. The word-count version is `fig11_direct_vs_spillover_wordcount.png`.

**Table 10.** Pooled direct and spillover effects, Δ recall in percentage points (mean [95% CI]).

{{table:G_summary_pooled}}

This is the central finding. In all three models and every pair, **the effect of English is confined to the switched words.**

- In the subword models, slot words are recovered 21–41 pp less often from code-mixed sources. In ByT5 they are recovered 46–69 pp less often.
- In the one anchor case (NLLB, C3 vs C2 → C6), slot words are recovered 7 pp *more* often.
- Pooled, context words change by at most ±1.9 pp in every model, even in ByT5, which loses 29 chrF++ overall. Individual bins with few sentences vary more, with wide CIs.

English neither helps the model understand the rest of the sentence nor disturbs it. The slot loss per word is roughly constant across ratio bins: −20, −20, −29 and −27 pp for C4 vs C1 → C6. Each English word is therefore a roughly fixed-cost lexical-choice problem, and the sentence-level cost scales with the **share** of the sentence that is English.

### 4.8 Why English costs: lost copyable information (RQ17)

![Dialect distance](../result/figures/fig18_dialect_distance.png)

**Figure 14.** Quality and within-sentence Δ by tercile of dialect distance between the Standard Bangla source and the Sylheti reference.

The penalty depends strongly on dialect distance. For C4 vs C1 → C6 it shrinks from −12.9 in the closest tercile to −10.6 and then −4.6 in the most distant one (Spearman ρ = 0.26, p < 0.001).

Where Sylheti keeps the Standard Bangla word, a clean source lets the model copy it. A code-mixed source replaces that word with English, which must be translated and can be translated in several ways. The "noise" of English is therefore mostly **the loss of information that the clean source gives away for free**, not confusion.

![Dialect fidelity](../result/figures/fig13_dialect_fidelity.png)

**Figure 15.** Dialect-marker recall, Standard-Bangla leakage and identity collapse for clean and code-mixed sources.

Dialect fidelity confirms this. In the main model (NLLB and ByT5 agree; see [`result/tables/H_summary.md`](../result/tables/H_summary.md)):

- dialect-marker recall outside the English slots is the same from code-mixed and clean sources (60.4% vs 60.8%);
- Standard-Bangla leakage is the same (20.2% vs 20.9%);
- outputs identical to Standard Bangla are rare (1.4% vs 3.5%).

**English does not push the model back to Standard Bangla.**

### 4.9 Copy or translate: the script decides (RQ9)

![English handling](../result/figures/fig14b_english_handling_ratio.png)

**Figure 16.** Untranslated-English rate (C6/C8 targets) and English retention (C7/C9 targets) by ratio bin. The word-count version is `fig14_english_handling_wordcount.png`.

**Table 11.** English handling, pooled (mean [95% CI], %).

{{table:I_summary}}

- **Into Bangla-script C6**, models leave virtually no English untranslated (≤ 0.3%).
- **Into romanized C8**, which shares the Latin script of the English words, they leave **25–40%** untranslated, and 68% of C3 → C8 outputs keep at least one English word.
- **Where English should be kept** (C7, C9), models keep 97–99% of it, and these are the best-scoring directions.

For readers who accept English inside Sylheti text, a code-mixed target is both the more faithful and the more reliable choice. A romanized target needs explicit handling of English, for example a lexicon or constrained decoding.

### 4.10 Count or ratio? (RQ2, H2)

![Count vs ratio](../result/figures/fig07_count_vs_ratio.png)

**Figure 17.** Variance in the within-sentence Δ explained by count, ratio or both (main model), beyond log length and dialect distance.

**Table 12.** Count vs ratio for both outcomes and all models: ΔR² of each predictor, unique contribution, and the better single predictor by AIC.

{{table:E_summary}}

With the within-sentence penalty as the outcome, count and ratio each explain 6–24% of the variance where English has an effect. Neither adds more than 3% once the other is in the model.

Iso-count and iso-ratio correlations are mostly negative. Within a fixed tier, a higher ratio hurts, and within a fixed ratio bin, more words hurt.

By AIC the ratio is the better single predictor in {{value:aic_ratio}} of {{value:aic_n}} fits, the count in {{value:aic_count}}, and {{value:aic_tie}} are ties. The count wins mainly on C3 → C8, where every English word is a temptation to copy.

**H2 is weakly supported.** 60%+ is the hardest bin for C6 and C8 targets, but count and ratio are largely interchangeable.

### 4.11 Which English words cost least? (RQ5–RQ7, H4)

![Token types](../result/figures/fig12_anchor_by_token_type.png)

**Figure 18.** Tier-standardized Δ chrF++ by property of the English words, main model. Hollow markers show raw means.

**Table 13.** Tier-standardized Δ chrF++ by token property, per model.

{{table:G_token_type_summary}}

For C4 vs C1 → C6 the two subword models give almost the same estimates. ByT5 ranks the properties in the same order at about three times the cost:

| Property of the English words | NLLB / BanglaT5 Δ chrF++ | ByT5 Δ chrF++ |
|---|---|---|
| only nouns | −8.0 | −27.0 |
| includes an adjective or adverb (no verb) | about −10 | −29.3 |
| includes a verb | −10 to −12 | −32.2 |
| established loanword | −6 to −8 | −24.0 |
| fresh switch | −9.5 | −29.0 |
| one contiguous span | −14 | −41.8 |
| scattered switches | −10 | −30.4 |

**In all three models, nouns and established loanwords are the cheapest switches.** Contiguous English phrases, which have to be rebuilt as a whole, are the most expensive. None of these types is an anchor from a Bangla-script source. With NLLB, the Banglish anchor (C3 vs C2) comes from noun-only (+1.6) and sentence-initial (+1.8) switches. **H4 is partly supported.**

### 4.12 Errors and metric agreement (RQ16, RQ18)

![Error taxonomy](../result/figures/fig15b_error_taxonomy_ratio.png)

**Figure 19.** Error-type rates by ratio bin, main model. The word-count version is `fig15_error_taxonomy_wordcount.png`.

The dominant error types into C6 are Standard-Bangla leakage (40% of C4 → C6 outputs), missed dialect markers (26%) and spelling drift (19%). Omission, addition and wrong script stay at or below 4.5% at every level. Into C7, exact matches rise from 10% of outputs in the 1–20% bin to 52% at 60%+.

![Metric agreement](../result/figures/fig16_metric_agreement.png)

**Figure 20.** Sentence-level Spearman ρ between chrF++, BLEU and LaBSE per direction, tier and bin.

- chrF++ and BLEU agree closely at every tier and bin (median ρ = 0.88).
- LaBSE agrees less (median 0.70), and a sanity check shows it is unsuitable here. Copying the *English* source unchanged into a Sylheti slot scores 78/100 on LaBSE but 0.4 on chrF++, because the multilingual encoder maps a sentence and its translation to nearby points.
- Agreement does not degrade systematically with mixing.

**The automatic part of H7 is not supported.** Human ratings are still needed.

### 4.13 Robustness across models (H5)

![Sensitivity slopes](../result/figures/fig17_sensitivity_slopes.png)

**Figure 21.** Mixing-sensitivity slopes: change in chrF++ per +10 pp of English ratio, length-adjusted, with cluster-robust 95% CIs.

**Table 14.** Sensitivity slopes per model.

{{table:L_summary}}

The two subword models degrade at similar rates as English increases:

- about −1 to −2 chrF++ per +10 pp into C6;
- about −3 into C8;
- about +4 into C7 and C9.

The copy baseline degrades much faster into C6 (−5.4), so fine-tuning absorbs most, but not all, of the English.

**ByT5 is the exception.** Into C6 it degrades as fast as the copy baseline (−4.7 to −5.5 per +10 pp). Into C7 and C9, where English is kept, it matches the other models (+4.0 to +4.4). It does not leave English untranslated into C6 (0.0%), so the loss is not copying. It renders English words as wrong Bangla words, for example *slowly* → সম্ভব ("possible") and *chemical* → স্বাভাবিক ("natural"). Its loss falls on the slot words (−69 pp), not the context (−1.9 pp).

A byte-level model fine-tuned on about 3,600 sentences learns Sylheti spelling edits well. It does not learn an English → Bangla-script lexicon, which a subword multilingual model brings from pre-training. Two caveats apply. ByT5 had a smaller budget (0.56 passes over its pairs), and it fell into repetition loops on 2.1–2.5% of code-mixed inputs against 0.6–0.7% of clean ones. Both make this estimate a lower bound on what a byte-level model can do.

A final check uses 29 sentences that occur in more than one tier with different numbers of English words. The higher-tier version scores −9.2 chrF++ lower into C8 from Banglish (p = 0.04) and about +10 higher into C7 and C9 (p ≤ 0.011). This matches the ratio results without any between-sheet comparison.

### 4.14 Hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** inverted U over 1–5 words | **Not supported.** The apparent rise over tiers is shared by the clean control. Within-sentence, English never helps more at 2–3 words from a Bangla-script source. | §4.3, §4.6 |
| **H2** ratio > count; 60%+ hardest | **Weakly supported.** 60%+ is hardest for C6/C8, but ratio and count are nearly interchangeable. | §4.4, §4.10 |
| **H3** Banglish beats romanized Bangla | **Model-dependent.** Yes for NLLB (+1.5, up to +6 at tiers 1–2); not for BanglaT5 overall; strongly not for ByT5 (−20.8). | §4.6 |
| **H4** nouns anchor, verbs hurt | **Partly supported.** Nouns and loanwords cost least, and verbs and spans cost most, but nothing anchors from a Bangla-script source. | §4.11 |
| **H5** byte-level best on romanized targets, subword best on Bangla script | **Refined.** The deciding factor is not the target script but whether English has to be translated. ByT5 is best on every copy-and-edit direction in both scripts (C1 → C6, C2 → C6, C2 → C8, C3 → C9, C4 → C7). It is worst when English must become Bangla script (C3 → C6, C4 → C6) and below the subword models on C3 → C8. | §4.2, §4.13 |
| **H7** metric agreement weakens with mixing | **Not supported** (automatic part). | §4.12 |

---

## 5. Discussion

**Does a little English help or hurt?** For a Sylheti target in Bangla script, English in a Bangla-script source **hurts in proportion to how much of the sentence it occupies**, and it hurts only where it sits. The size of the penalty depends on what the clean alternative would have given away:

- When Sylheti keeps the Standard Bangla word, the clean source supplies it, and English turns it into a translation problem.
- When Sylheti diverges, the clean word helps little and English costs little.

Read this way, "anchor vs noise" is less a property of English than a property of **what English displaces**.

**The one anchor is informative.** Romanized Bangla is itself noisy (*porate / poraite / parate*), and an English word in it is a stable, high-frequency token. A model that knows English (NLLB) uses that token to pin down the slot, mostly for nouns and at low mixing. A Bangla-centric model (BanglaT5) does not. This supports the intuition behind H3, but makes it depend on the model's English competence. That matters when choosing a backbone for user-generated Banglish.

**Architecture decides who can absorb English.** Dialect rewriting is mostly character-level editing, which a byte-level model does best. Translating an English word into Bangla script is a lexical mapping, which a subword multilingual model brings from pre-training. A byte-level model fine-tuned on a few thousand sentences lacks it. For code-mixed input, a practical design could combine the two: a subword model, or a bilingual lexicon, for the English slots, and byte-level editing for the dialect.

**A methodological lesson for graded code-mixing datasets.** Building tiers as separate sheets, with separate source sentences and separate translation passes, creates differences between tiers that have nothing to do with mixing. Our clean-source control exposes them. Two designs avoid them:

1. measuring intensity as a **ratio**, which cuts across sheets;
2. comparing each sentence **with itself**.

We recommend that future graded datasets include a clean counterpart for every mixed sentence, as SylMix-9 does, and that they report within-sentence differences.

**Practical implications.**

1. *Do not filter English out of the input.* It does not derail the translation of the surrounding words.
2. *Expect a cost* of roughly 1–2 chrF++ per 10% of English into Bangla-script Sylheti, concentrated on the English words themselves.
3. *Handle English explicitly for romanized targets*, because models copy it across scripts that share an alphabet.
4. *Prefer code-mixed Sylheti output* where the audience accepts it. It is the most accurate output and preserves what the writer chose to say in English.
5. *One multi-view model can serve all views.* It lets a single deployment offer users their preferred script and mixing style.

**Relation to the literature.** Prior Bangla code-mixing work treats mixing as a property of the input to classify. We treat it as a controlled dose and measure the translation response, the kind of evaluation that code-switching benchmarks such as LinCE and GLUECoS call for. That English costs mainly *locally* is consistent with the Matrix Language Frame view (Myers-Scotton, 1993). In it, Bangla, and Sylheti in the output, supplies the grammatical frame, while English supplies content morphemes, mostly nouns. The model keeps the frame intact and pays only for the inserted content.

**Threats to validity.** The main threats are the single training run per model, the silver English view, and automatic metrics only. They are discussed in §7.

---

## 6. Conclusion and future work

We curated SylMix-9, a 4,791-sentence, nine-view corpus of Bangla, code-mixed Bangla and Sylheti with controlled English mixing. We fine-tuned three state-of-the-art Bangla-capable models as multi-view translators on a single 4 GB GPU and measured how English affects translation into Sylheti, by word count, by ratio and within each sentence. We found that:

- English in the source **costs quality in proportion to its share of the sentence**;
- the cost falls **only on the switched words**, not on their context;
- it mainly reflects **lost copyable information**, not confusion;
- it does **not** push models back to Standard Bangla;
- English helps only the multilingual model, and only for romanized input;
- a byte-level model is the best copy-and-edit dialect translator, but English costs it three times as much;
- per-tier comparisons in graded datasets can be confounded, while ratio bins and within-sentence differences are robust.

**Future work** takes up the blueprint questions this budget excluded:

- human evaluation per tier and bin (H7);
- controlled romanization-noise injection (RQ10);
- single-pair vs multi-view training, and mix-level control tokens (RQ11–RQ12);
- pivoting through Standard Bangla (RQ13);
- few-shot LLM baselines (RQ14);
- learning curves and synthetic mixing (RQ15);
- English-aware decoding for romanized targets.

---

## 7. Limitations

- **No human evaluation.** All judgments are automatic. chrF++ penalizes legitimate Sylheti spelling variants, and the semantic metric (LaBSE) is not valid for this task (§4.12). Native-speaker ratings of a stratified sample per tier and ratio bin are the most important next step, and they are needed to test H7 properly.
- **One reference per sentence.** Sylheti has no standard orthography. A single reference undercounts correct outputs, most of all for romanized Sylheti (C8, C9).
- **Silver English view.** C5 was machine-translated, so results for C5 sources are indicative only.
- **Tier sheets differ in more than English.** The five tiers were compiled as separate sheets. They differ in sentence length, source genre and how literally Sylheti was written (dialect distance 0.45 in tier 1 vs about 0.22 in tiers 3–5). We control for this with within-sentence differences, ratio bins, length and dialect-distance covariates and tier fixed effects, but not every possible sheet effect can be ruled out. A future release would gain from drawing all tiers from one sentence pool.
- **Single run per model, reduced budget.** No seeds, ablations or hyper-parameter search were run, following the compute constraint of this study. ByT5 received a reduced budget (2,000 steps, 8 directions), so its results are a lower bound.
- **Automatic linguistic annotation.**
  - POS tags come from an English tagger applied to the English span.
  - Loanword status is approximated by the presence of the word in the clean romanized view.
  - Slot alignment uses a word-level diff.

  All three are noisy.
- **Scale.** The test set (955 sentences) is large enough for pooled and per-tier estimates. The 60%+ bin (n ≈ 45) and some tier × ratio cells are small, and their intervals are wide.

## 8. Ethics and data statement

The source sentences come from public text (novels, PDFs, Wikipedia, social-media comments). They were rewritten by the team into each view and contain no personal information that we are aware of. Sylheti translations were produced and verified by native speakers. Dialect MT can help Sylheti speakers access content, but systems that fall back to Standard Bangla may also erode dialect visibility; we therefore report dialect fidelity, not only overlap. The models are research artifacts and are not suitable for high-stakes use (medical, legal) without human review.

## 9. Reproducibility

| Step | Command | Output |
|---|---|---|
| Curate | `python modeling/data_prep.py` | `data/processed/`, `modeling/reports/data/` |
| Train | `python modeling/train.py --model {nllb600m, banglat5, byt5small}` | checkpoints, `modeling/reports/<model>__multiview/` |
| Predict | `python inference/predict_test.py --model …` | `inference/outputs/` |
| Evaluate | `python result/evaluate.py` | `result/metrics/` |
| Analyse | `python result/analysis.py` | `result/tables/`, `result/figures/`, `result/analysis_summary.json` |
| Model reports | `python modeling/report_models.py` | `modeling/reports/` (diagrams, training curves, comparison) |
| Build pages | `python result/build_readme.py` | `result/README.md`, this paper (`research_paper/README.md`) |
| All | `python run_pipeline.py` | everything above |

Seed 13 is fixed throughout. Hardware: one RTX 3050 laptop GPU (4 GB).

## References

**Models, metrics and methods**

- Bhattacharjee, A., Hasan, T., Ahmad, W. U., & Shahriyar, R. (2023). BanglaNLG and BanglaT5: Benchmarks and resources for evaluating low-resource natural language generation in Bangla. *Findings of EACL 2023*.
- Feng, F., Yang, Y., Cer, D., Arivazhagan, N., & Wang, W. (2022). Language-agnostic BERT sentence embedding. *ACL 2022*.
- Gambäck, B., & Das, A. (2014). On measuring the complexity of code-mixing. *Proceedings of the 1st Workshop on Language Technologies for Indian Social Media*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. *ICLR 2022*.
- Myers-Scotton, C. (1993). *Duelling Languages: Grammatical Structure in Codeswitching*. Oxford University Press.
- NLLB Team (2022). No Language Left Behind: Scaling human-centered machine translation. *arXiv:2207.04672*.
- Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a method for automatic evaluation of machine translation. *ACL 2002*.
- Poplack, S. (1980). Sometimes I'll start a sentence in Spanish y termino en español. *Linguistics*, 18(7–8).
- Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. *WMT 2015*.
- Popović, M. (2017). chrF++: words helping character n-grams. *WMT 2017*.
- Post, M. (2018). A call for clarity in reporting BLEU scores. *WMT 2018*.
- Rei, R., Stewart, C., Farinha, A. C., & Lavie, A. (2020). COMET: A neural framework for MT evaluation. *EMNLP 2020*.
- Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. *ICML 2018*.
- Xue, L., Barua, A., Constant, N., Al-Rfou, R., Narang, S., Kale, M., Roberts, A., & Raffel, C. (2022). ByT5: Towards a token-free future with pre-trained byte-to-byte models. *TACL*, 10.

**Code-mixing benchmarks**

- Aguilar, G., Kar, S., & Solorio, T. (2020). LinCE: A centralized benchmark for linguistic code-switching evaluation. *LREC 2020*.
- Khanuja, S., Dandapat, S., Srinivasan, A., Sitaram, S., & Choudhury, M. (2020). GLUECoS: An evaluation benchmark for code-switched NLP. *ACL 2020*.
- Srivastava, V., & Singh, M. (2020). PHINC: A parallel Hinglish social media code-mixed corpus for machine translation. *W-NUT 2020*.

**Bangla dialect and code-mixing literature.** These are cited by title, as listed in `research/List of Source Papers.pdf`, with years and sizes as reported there. Full bibliographic details should be checked against the original publications before submission.

- *Kothon: A large-scale dataset for machine translation of the Chittagonian and Sylheti dialects into Standard Bangla* (2026).
- *A dataset for translating local Bangla (Sylheti) dialects into Standard Bangla* (Prama & Oni, 2026).
- *ONUBAD: A comprehensive dataset for automated conversion of Bangla regional dialects into Standard Bengali dialect* (2025).
- *BhashaBodh: Bridging Bangla dialects and Romanized forms through machine translation* (2025).
- *Vashantor: A large-scale multilingual benchmark dataset for automated translation of Bangla regional dialects to Bangla language* (2023).
- *BanglaDial: A merged and imbalanced text dataset for Bengali regional dialect analysis* (2025).
- *Dataset on multiregional variations of Bangla language (BD-Dialect)* (2026).
- *ChatgaiyyaAlap: A dataset for conversion from Chittagonian dialect to Standard Bangla* (2025).
- *ChakmaBridge: A multilingual romanization dataset for Bangla and Chakma* (2025).
- *A parallel dataset for Standard Bangla to seven regional dialects*.
- *Poly-dialectal neural machine translation system for Bangla regional dialects*.
- *Bridging dialects: Translating Standard Bangla to regional variants using neural models*.
- *Improving Bangla linguistics: Advanced LSTM, Bi-LSTM, and Seq2Seq models for translating Sylheti to Modern Bangla*.
- *Transformer-based low-resource language translation: A study on Standard Bengali to Sylheti*.
- *Sylheti to Standard Bangla neural machine translation: A deep learning-based dialect conversion approach*.
- *Quantifying linguistic variation in Bangla through dialect-to-dialect translation metrics*.
- *Meaning over morphology: A multi-metric benchmark of LLMs for Bangla dialect translation*.
- *BANGLA CHQ PRANTIK: A clinical question answering dataset for Bangla dialects*.
- *When LLMs struggle: Reference-less translation evaluation for low-resource languages*.
- *BnSentMix: A diverse Bengali–English code-mixed dataset for sentiment analysis* (2024).
- *BE-CodeMix-3: A manually annotated sentiment dataset of social media comments*.
- *SentMix-3L: A novel code-mixed test dataset in Bangla–English–Hindi for sentiment analysis*.
- *Bengali & Banglish: A monolingual dataset for emotion detection in linguistically diverse contexts*.
- *Offensive language identification in transliterated and code-mixed Bangla*.
- *PolCSBD: A contextual dataset of code-mixed Bengali and Banglish for political counter-speech detection*.
- *MixSarc: A dataset for sarcasm detection in code-mixed Bangla–English social media text*.
- *Shadhu-Cholito detection across scripts: A comprehensive approach to Banglish and Bengali register classification*.
- *Mixed-Distil-BERT: Code-mixed language modeling for Bangla, English, and Hindi*.
- *BanglaTLit: A benchmark dataset for back-transliteration of Romanized Bangla* (2024).
- *Data-augmentation for Bangla–English code-mixed sentiment analysis: Enhancing cross-linguistic contextual understanding*.
- *A transformer-based perspective to Bangla–English code-mixed sentiment analysis*.
- *Literature review of code-mixed translation and transliteration (2018–2025)*.
- *Systematic review of neural machine translation for low-resource languages*.
- *Low-resource neural machine translation: A systematic literature review*.
- *Large language models for machine translation: A systematic review*.
- *Resources and methods for Bangla regional dialects: A literature review of recent corpora and models*.
- *Exploring open proceedings: A survey on code-switching research in natural language processing*.

## Appendix A. Novelty assessment

The evaluation report in `research/` credited the project with a corpus of "20,000+ sentences" and called it "categorically original". After curating the data and reviewing the 52 source papers, our assessment is:

| Claim | Assessment |
|---|---|
| Corpus size 20,000+ | **Not supported.** The workbook has 5,000 rows, and 4,791 remain after curation. Four Sylheti views × 5,000 rows give 20,000 Sylheti *segments*, which is probably where the number comes from, but they are four renderings of the same sentences, not 20,000 independent ones. |
| Largest Sylheti corpus | **No.** Kothon (9,300 pairs) is larger, and the Sylheti–Standard corpus (5,002) is about the same size. |
| Synthetic data | **No.** The mixing is *controlled* by annotators, not generated. Only the English view (C5) is machine-translated. |
| Sylheti as the *target* of code-mixed input | **New, as far as we can tell.** Prior Sylheti work translates clean Standard Bangla, mostly *into* Standard Bangla. |
| Graded, balanced English mixing as a controlled variable | **New** for Bangla and its dialects. Prior code-mixed Bangla corpora are scraped, and mixing is incidental. |
| Nine aligned views, including code-mixed and romanized Sylheti | **New.** BhashaBodh and ChakmaBridge align romanized forms, but neither has code-mixed dialect views. |
| Within-sentence counterfactual and direct/spillover decomposition | **New as an analysis**, and the main scientific contribution of this paper. Only a dataset with clean and mixed versions of every sentence allows it. |

**Impact.** The data contribution is *alignment depth and control*, not scale. The scientific contribution is a measurement design that gives a causal answer to "does English help or hurt", together with the warning that per-tier curves from separately compiled sheets can mislead. Suitable venues are a dialect or code-switching workshop (VarDial, CALCS), a regional ACL conference (IJCNLP-AACL, LoResMT), or a resource track (LREC-COLING).
