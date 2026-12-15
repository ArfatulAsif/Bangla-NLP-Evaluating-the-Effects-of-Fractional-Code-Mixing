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

Exact-match metrics penalize legitimate regional variants. *Meaning Over Morphology* therefore recommends semantic metrics, and *When LLMs Struggle* studies reference-less evaluation for low-resource languages. Embedding metrics such as COMET (Rei et al., 2020) and LaBSE similarity (Feng et al., 2022) rely on encoders that were never trained on Sylheti or romanised text, so their validity here is itself a question. We use **chrF++** (Popović, 2017) as the primary metric because character n-grams tolerate the spelling variation of a language without a standard orthography. We report **BLEU** (Papineni et al., 2002; sacreBLEU, Post, 2018) for comparability, and test the semantic metric directly (Section 4.9).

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

### 3.1 The SylMix-9 dataset

Five team members collected sentences from novels, PDFs, Wikipedia, and YouTube and Facebook comments. Three members produced the code-mixed and romanised Bangla views. Two native Sylheti speakers translated and verified the Sylheti views. The English view was produced with Google Translate and is treated as **silver**. The workbook has one sheet per tier (One Word … Five Word), each with 1,000 rows and nine aligned columns:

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
* **LaBSE similarity**: cosine of hypothesis and reference embeddings × 100. Exploratory; see §4.9.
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

Trends are tested with Spearman's ρ, Holm-corrected. Every intensity curve is drawn next to a **clean-source control**: the same sentences translated from their clean counterpart (C1 for C4, C2 for C3), grouped by the intensity of their code-mixed version. The control contains no English, so wherever it moves together with the code-mixed curve, the movement is not caused by English. This control turned out to matter (§4.2).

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

**Robustness.** The *mixing-sensitivity slope* is the OLS slope of chrF++ per +10 percentage points of English ratio, and per extra English word, both length-adjusted with cluster-robust CIs. It is computed for each model and direction. All counterfactual and decomposition analyses are run for every model.

**Main model.** Single-model analyses (heat maps, token types, dialect fidelity, error taxonomy) use one main model, chosen before looking at the test set: the model trained on all 14 directions with the best mean dev chrF++.

### 3.8 Result preparation and reproducibility

Every number and figure in this paper is produced by code:

`data_prep.py → train.py → predict_test.py → evaluate.py → analysis.py`

`run_pipeline.py` runs the whole chain. Random seeds are fixed (seed 13), and the curated data, splits, predictions and sentence-level metrics are saved as CSV files.
