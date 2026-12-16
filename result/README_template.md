# Results

Every number, table and figure on this page is produced by code:

```
result/evaluate.py      ->  result/metrics/*.csv   one row per test sentence × direction × system
result/analysis.py      ->  result/tables/*.csv|md, result/figures/*.png, result/analysis_summary.json
result/build_readme.py  ->  this README (tables pasted from result/tables/; the prose is written by hand)
```

**Test set.** 955 held-out sentences:
- tiers 1–5: 186 / 178 / 199 / 219 / 173 sentences;
- ratio bins 1–20 / 21–40 / 41–60 / 60%+: 397 / 351 / 161 / 46 sentences, measured on the mixed-script source C4.

Every system translates every sentence in each of its trained directions: 14 directions for NLLB and BanglaT5, 8 for ByT5. Unless stated otherwise:
- intervals are 95% bootstrap CIs (2,000 resamples);
- ▲ / ▼ mark a Holm-corrected Wilcoxon p < 0.05 with English helping / hurting;
- "main model" means **BanglaT5**, the model trained on all 14 directions with the best dev chrF++ (71.99 vs 69.22 for NLLB; ByT5, trained on 8 directions with a reduced budget, reached 67.36). It was chosen before the test set was scored.

---

## 0. Key findings

1. **Fine-tuning works, and the target script matters more than mixing.** Bangla-script Sylheti targets are easy, with up to 85 chrF++ (C4 → C7). Romanized Sylheti targets (C8) are the hardest: the best is 68 chrF++ (C2 → C8), and from code-mixed sources only 48–53, because romanized Sylheti has no standard spelling. Copying the source is a strong baseline for same-script directions (e.g. 71 for C1 → C6), and every trained model beats it.
2. **Raw per-tier curves are misleading.** Translated from its *clean* source (no English at all), the same sentences score 65–69 in tiers 1–2 but 79–85 in tiers 3–5 (main model, C1 → C6). The tier sheets differ in how literally Sylheti was written (dialect distance 0.45 in tier 1 vs about 0.22 in tiers 3–5). The ratio bins are almost free of this confound: the clean-source control stays flat across bins (76–79).
3. **For the same sentence, English is mostly noise.** Compared with its clean counterpart, the code-mixed source loses:
   - C4 vs C1 → C6: **−9.4 chrF++** [−10.4, −8.4] (main model). The loss grows with the ratio, from −4.7 (1–20%) to −21 (60%+), and English hurts 63% of sentences.
   - Romanized targets lose even more (C3 vs C2 → C8: −15).
   - The **only anchor effect** is Banglish vs romanized Bangla into Bangla-script Sylheti (C3 vs C2 → C6). It appears with NLLB (+1.5 overall, +5 to +6 at tiers 1–2) but not with BanglaT5 (−0.5, n.s.).
   - The byte-level **ByT5 loses about three times as much** (C4 vs C1 → C6: −28.8; C3 vs C2 → C6: −20.8). It cannot translate English words into Bangla script, although it is the best model on every copy-and-edit direction (e.g. C1 → C6 81.4, C4 → C7 84.8).
4. **The damage is local.** Splitting each reference into the words English replaced (slots) and the shared context:
   - the loss sits almost entirely on the **switched words themselves**: −22 percentage points (pp) of slot recall (C4 vs C1 → C6; −69 pp for ByT5);
   - **context words are unaffected**: −0.8 pp, CI within ±1.5 pp (at most −1.9 pp in any model).

   English neither anchors nor disrupts the surrounding Sylheti. It costs a roughly fixed amount *per switched word*, so the sentence-level cost scales with the *share* of the sentence that is English.
5. **"Noise" is mostly lost copyable information.** The penalty shrinks from −12.9 to −4.6 chrF++ as dialect distance grows (C4 vs C1 → C6). When Sylheti stays close to Standard Bangla, the clean source simply hands the model the right word.
6. **Script decides whether English is copied.**
   - Into Bangla-script C6, untranslated English stays below 0.5%.
   - Into romanized C8, which shares the Latin script of the English words, 25–40% of English words are left untranslated.
   - Where the target keeps English (C7, C9), models keep 97–99% of it correctly.
7. **English does not push the output back to Standard Bangla.** Dialect-marker recall and Standard-Bangla leakage are the same from code-mixed and clean sources, in all three models: leakage 20.2% (C4 source) vs 20.9% (C1 source) in the main model.
8. **Count vs ratio.** The two carry almost the same information. Each explains 6–24% of the variance of the within-sentence penalty, but neither adds more than about 3% on top of the other. By AIC the ratio is slightly ahead: it wins {{value:aic_ratio}} of {{value:aic_n}} fits across {{value:aic_models}} models, against {{value:aic_count}} for the count and {{value:aic_tie}} ties. The count wins mainly on C3 → C8, where every English word is a temptation to copy.

---

## 1. Overall quality per direction (RQ8)

![](figures/fig01_leaderboard.png)

![](figures/fig02_source_target_heatmap.png)

**Corpus chrF++ on the test set** (BLEU: [tables/A_leaderboard_bleu.md](tables/A_leaderboard_bleu.md); all metrics: [tables/A_leaderboard_full.md](tables/A_leaderboard_full.md)):

{{table:A_leaderboard_chrf}}

- Mixed-script source → mixed-script target (C4 → C7) is the easiest direction. Standard Bangla → Sylheti (C1 → C6) is next.
- Romanized Sylheti (C8) is the hardest target. From Bangla-script sources it trails C6 by about 23–25 points (C1: 79.5 vs 54.9; C4: 70.7 vs 47.8), because romanized Sylheti spelling is unstandardized. Changing script is costly in both directions: from a romanized source, C2 → C8 (67.0) beats C2 → C6 (60.3).
- English-only sources (C5, silver) are the worst, which confirms that the Bangla content of a code-mixed source is what carries the translation.
- **ByT5 (byte-level) splits the directions in two.** It is the best model on every copy-and-edit direction: C1 → C6 81.4, C2 → C6 64.4, C2 → C8 67.8, C3 → C9 74.1 and C4 → C7 84.8. It is by far the worst where English must be turned into Bangla script: C3 → C6 45.6 and C4 → C6 55.0, against 58–72 for the subword models (§13).

---

## 2. Word count: 1, 2, 3, 4, 5 English words, separately and pooled (RQ1)

![](figures/fig03_quality_by_wordcount.png)

**Main model, mean sentence chrF++ per tier** (CIs for every system: [tables/B_wordcount_chrf_by_level.md](tables/B_wordcount_chrf_by_level.md); cell sizes: [tables/B_wordcount_cell_sizes.md](tables/B_wordcount_cell_sizes.md); Spearman trend tests: [tables/B_wordcount_trend_test.md](tables/B_wordcount_trend_test.md)):

{{table:B_wordcount_main_model}}

**Read this table with the clean-source rows (C1, C2) in view.** They contain *no English*, yet they move across tiers as much as the code-mixed rows do: C1 → C6 goes from 65–69 to 79–85. Per-tier differences therefore mostly reflect *which sheet* a sentence came from, not how many English words it has. The within-sentence analysis (§5) removes this sheet effect.

---

## 3. Ratio bins: 1–20%, 21–40%, 41–60%, 60%+, separately and pooled (RQ2, RQ3)

![](figures/fig04_quality_by_ratio_bin.png)

**Main model, mean sentence chrF++ per ratio bin** (bins measured on the actual source view: C3 for C3 sources, C4 otherwise; CIs for every system: [tables/C_ratio_chrf_by_level.md](tables/C_ratio_chrf_by_level.md); cell sizes: [tables/C_ratio_cell_sizes.md](tables/C_ratio_cell_sizes.md); trend tests: [tables/C_ratio_trend_test.md](tables/C_ratio_trend_test.md)):

{{table:C_ratio_main_model}}

Here the clean controls stay flat (C1 → C6: 76–79), so the ratio gradient is a genuine effect of English:
- For **targets without English** (C6, C8), quality falls steadily as the ratio rises (C4 → C6: 72 → 58; C3 → C8: 55 → 34).
- For **targets that keep English** (C7, C9), it rises (C4 → C7: 78 → 91), because more of the output is simply copied.

![](figures/fig05_ratio_dose_response.png)

**No sweet spot (RQ3).** The continuous LOWESS curves seem to peak around 20% English. The clean-source control (dashed) shows the same rise, so the peak is a property of the sentences, not of the English. Beyond about 20%, quality falls monotonically for C6/C8 targets. There is no tipping point at which extra English starts to help.

---

## 4. Word count × ratio together

![](figures/fig06_tier_x_ratio_heatmap.png)

![](figures/fig06b_tier_x_ratio_delta.png)

The second heat map shows the within-sentence effect (§5) for every cell. Within each tier row, the penalty deepens from left to right as the ratio grows. Within each ratio column, tiers 3–5 lose more than tiers 1–2, partly because their Sylheti is closer to Standard Bangla (§10). Table: [tables/D_tier_x_ratio_delta.md](tables/D_tier_x_ratio_delta.md).

### 4.1 Count or ratio? (RQ2, H2)

![](figures/fig07_count_vs_ratio.png)

OLS, cluster-robust by base sentence, controlling for log length and dialect distance. "Unique" = the variance a predictor adds once the other is already in the model:

{{table:E_summary}}

Count and ratio are strongly collinear (*r = k / n*), and each explains a similar share of the within-sentence penalty. The ratio has a small edge for the mixed-script source (C4), and the count has an edge for the romanized source into romanized Sylheti (C3 → C8), where every English word is a copy temptation. The iso-count and iso-ratio correlations ([tables/E_iso_count_iso_ratio.md](tables/E_iso_count_iso_ratio.md)) are negative in both directions: within a fixed tier, more ratio hurts, and within a fixed ratio bin, more words hurt. **H2 is only weakly supported**: the ratio is the better single summary for Bangla-script sources, but not by much.

---

## 5. Anchor or noise? The within-sentence counterfactual (RQ4, H3)

Each test sentence exists with English (C4, C3) and without it (C1, C2), with the same reference. Δ = chrF++(mixed source) − chrF++(clean source), for the same model and target.

![](figures/fig08_anchor_noise_by_wordcount.png)

![](figures/fig09_anchor_noise_by_ratio.png)

**Main model, Δ by word count:**

{{table:F_summary_wordcount}}

**Main model, Δ by ratio bin:**

{{table:F_summary_ratio}}

**Share of sentences that English *hurts*, by ratio bin (main model, %):**

{{table:F_share_hurt_ratio}}

**Pooled Δ for every model:**

{{table:F_summary_pooled_all_models}}

- **Bangla-script code-mixed source (C4 vs C1): noise.** The loss is about −9 chrF++ in both subword models (−29 in ByT5) and grows steadily with the ratio. English hurts the majority of sentences in every bin.
- **Romanized target (→ C8): strong noise.** The model copies the Latin-script English words straight into the Latin-script output (§8).
- **Banglish vs romanized Bangla into Bangla-script Sylheti (C3 vs C2 → C6): the only anchor, and it depends on the model.** NLLB, which is massively multilingual and knows English well, gains from the English words, mainly at tiers 1–2. BanglaT5, which is Bangla-centric, does not, and ByT5 loses 21 points. **H3 holds only for a model that understands the English it is given**, and only at low mixing.

![](figures/fig10_english_continuum.png)

On the continuum from clean Bangla (0% English), through the five tiers, to full English (C5, 100%), quality falls overall. A Bangla-script source with no English is best. An English-only source is worst: 40.6, about 39 points below clean Bangla script and 20 points below clean romanized Bangla (main model).

---

## 6. Where does the effect act? Direct (switched words) vs spillover (context)

![](figures/fig11_direct_vs_spillover_wordcount.png)

![](figures/fig11b_direct_vs_spillover_ratio.png)

**Pooled over all sentences** (Δ recall in percentage points, mixed − clean):

{{table:G_summary_pooled}}

**Main model, by word count:**

{{table:G_summary_wordcount}}

**Main model, by ratio bin:**

{{table:G_summary_ratio}}

The sentence-level effect is almost entirely **direct**. The Sylheti words in the English slots are recovered 20–40 pp less often from the code-mixed source by the subword models, and 46–69 pp less often by ByT5. The **context** words, which are the same in both sources, are recovered just as well (|Δ| ≤ 1.9 pp pooled, in every model). English does not act as an anchor that helps the model with the rest of the sentence, and it does not destabilize the rest of the sentence either. The slot loss per word stays roughly constant across ratio bins, which is why the sentence-level penalty scales with the English *share*.

---

## 7. Which English words hurt least? (RQ5–RQ7, H4)

![](figures/fig12_anchor_by_token_type.png)

Tier-standardized Δ chrF++ (g-computation with tier fixed effects), for every model:

{{table:G_token_type_summary}}

- **Nouns hurt least** (−8.0 for C4 vs C1 → C6 in both subword models). Sentences that include an English verb or adjective/adverb lose more (−10 to −12). This partly supports H4: nouns are the least harmful, but they are still not anchors in Bangla script. ByT5 shows the same ordering at about three times the cost (nouns −27, verbs −32, contiguous spans −42).
- **Established loanwords** (−6 to −8) hurt a little less than fresh switches (−9.5), but the CIs overlap (n = 43).
- **One contiguous English span** (e.g. *perfect example of disaster*) costs more than scattered single words (−14 vs −10): a whole phrase must be rebuilt in Sylheti.
- With NLLB, the Banglish anchor (C3 vs C2) comes from noun-only and sentence-initial switches.

---

## 8. Copy or translate? English handling (RQ9)

![](figures/fig14_english_handling_wordcount.png)

![](figures/fig14b_english_handling_ratio.png)

UER = untranslated English left in a C6/C8 output; ETR = English correctly kept in a C7/C9 output (%):

{{table:I_summary}}

Script decides the behavior. Bangla-script outputs almost never contain Latin English. Romanized Sylheti outputs keep a quarter to two fifths of the English words, which a C8 reader does not expect. Targets that keep English (C7, C9) are easy: models keep 97–99% of English words, and these are the highest-scoring directions. **For a user who accepts English in Sylheti text, a code-mixed target is the more reliable choice (RQ9).**

---

## 9. Dialect fidelity: Sylheti or Standard Bangla? (RQ17)

![](figures/fig13_dialect_fidelity.png)

{{table:H_summary}}

Code-mixed and clean sources give the **same** dialect-marker recall (60.4% vs 60.8% for C4 vs C1, main model) and the same Standard-Bangla leakage (20.2% vs 20.9%). Identity collapse, where the output is exactly the Standard Bangla sentence, is rare (≤ 4.5%) and *less* frequent from code-mixed sources. English does not make the model fall back to Standard Bangla. Leakage is counted only on standard forms visible in both sources, so the comparison is fair.

---

## 10. Dialect distance (RQ17)

![](figures/fig18_dialect_distance.png)

Table: [tables/N_dialect_distance.md](tables/N_dialect_distance.md).
- Quality falls with the distance between Sylheti and Standard Bangla in every direction: C1 → C6 drops from 86 to 63 between the lowest and highest tercile.
- The English penalty shrinks as the distance grows: C4 vs C1 → C6 goes from −12.9 to −4.6. The closer Sylheti is to Standard Bangla, the more a clean source gives away by copying, so the "noise" is largely **lost copyable information**.

---

## 11. Error taxonomy (RQ18)

![](figures/fig15_error_taxonomy_wordcount.png)

![](figures/fig15b_error_taxonomy_ratio.png)

The dominant errors into C6 are:
- Standard-Bangla leakage;
- missed dialect markers;
- spelling drift (near-miss words).

Into C8, untranslated English adds to these: 68% of C3 → C8 outputs keep at least one English word. Omission, addition and wrong script are rare (≤ 4.5%). Exact matches into C7 rise from 10% (1–20%) to 52% (60%+), because a heavily mixed sentence is mostly copied. Leakage *falls* with the ratio only because fewer Standard-Bangla forms remain visible. Full table: [tables/J_error_taxonomy.md](tables/J_error_taxonomy.md).

---

## 12. Do the metrics agree? (RQ16, H7)

![](figures/fig16_metric_agreement.png)

- chrF++ and BLEU agree closely: sentence-level ρ is 0.75–0.95 pooled per direction (median 0.88 across all tier and bin cells).
- LaBSE similarity agrees less (median ρ 0.70 with chrF++, as low as 0.46 in single cells) and is **not valid** for this task: copying the English source unchanged (C5 → C6) scores 78/100 on LaBSE but 0.4 on chrF++. We therefore use chrF++ as the primary metric.
- Agreement does not systematically weaken as mixing grows.

Human ratings, needed for the human part of H7, are future work. Table: [tables/K_metric_agreement.md](tables/K_metric_agreement.md).

---

## 13. Robustness: mixing-sensitivity slopes per model

![](figures/fig17_sensitivity_slopes.png)

{{table:L_summary}}

Every trained model shows the same signs:
- **degradation** for C6/C8 targets: about −1 to −2 chrF++ per +10 pp of English into C6 for the subword models, and −3 to −5 into C8;
- **gains** for C7/C9 targets (+4 per +10 pp).

The copy baseline degrades far faster into C6 (−5.4), so fine-tuning removes most, but not all, of the sensitivity to English.

**ByT5 is the exception into C6.** It degrades as fast as the copy baseline (−4.7 to −5.5 per +10 pp), but it is not copying: no English is left untranslated in its C6 output. It renders English words as wrong Bangla words (e.g. *slowly* → সম্ভব "possible", *chemical* → স্বাভাবিক "natural"). A byte-level model fine-tuned on a few thousand sentences learns Sylheti spelling edits but not an English → Bangla-script lexicon, which subword multilingual models bring from pre-training. Two caveats apply:
- ByT5 had a reduced budget (0.56 passes over its pairs);
- its greedy decoding falls into repetition loops on 2.1–2.5% of code-mixed inputs, against 0.6–0.7% of clean ones.

Its numbers are therefore a lower bound.

**Matched multi-tier sentences.** 29 base sentences occur in two tiers of the test set ([tables/M_matched_multitier.md](tables/M_matched_multitier.md)). Their higher-tier version scores lower into C8 and higher into C7/C9, which matches the slopes above.

---

## 14. Hypotheses

| Hypothesis (blueprint) | Verdict | Evidence |
|---|---|---|
| **H1** inverted U: English helps up to 2–3 words, then hurts | **Not supported** | No within-sentence gain at any tier for Bangla-script sources. The apparent peak in raw curves is shared by the clean control (§3, §5). |
| **H2** ratio explains more than count; 60%+ hardest | **Weakly supported** | 60%+ is the hardest bin for C6/C8 targets, but count and ratio are nearly interchangeable once length and dialect distance are controlled (§4.1). |
| **H3** Banglish (C3) beats romanized Bangla (C2) | **Model-dependent** | Yes for NLLB into C6 (+1.5; +5 to +6 at tiers 1–2). No for BanglaT5, and strongly no for ByT5 (−20.8). Strongly no into C8 for every model (§5). |
| **H4** nouns anchor, verbs hurt | **Partly** | Nouns are the least harmful and verbs among the most, but nouns are not anchors from a Bangla-script source (§7). |
| **H5** byte-level best on romanized, subword best on Bangla script | **Refined** | What decides is whether English must be translated, not the target script. ByT5 is best on every copy-and-edit direction in both scripts (C1 → C6, C2 → C6, C2 → C8, C3 → C9, C4 → C7). It is worst when English must become Bangla script (C3 → C6, C4 → C6) (§1, §13). |
| **H7** (automatic part) metric agreement weakens with mixing | **Not supported** | chrF++ and BLEU stay aligned. LaBSE is unreliable at every level (§12). |

---

## File index

- `metrics/<system>.csv`: sentence-level metrics (chrF++, BLEU, LaBSE, UER, ETR, dialect-marker recall, leakage, slot/context recall, script, length, exact match) joined with every mixing descriptor.
- `metrics/<system>__corpus.csv`: corpus-level scores per direction.
- `tables/`: every table as `.csv` and `.md` (A leaderboard, B word count, C ratio, D joint, E count vs ratio, F counterfactual, G direct/spillover and token types, H dialect fidelity, I English handling, J errors, K metric agreement, L slopes, M matched sentences, N dialect distance).
- `figures/`: fig01–fig18 as above.
- `analysis_summary.json`: machine-readable summary of every analysis.
