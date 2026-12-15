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
