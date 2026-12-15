## 7. Limitations

- **No human evaluation.** All judgments are automatic. chrF++ penalizes legitimate Sylheti spelling variants, and the semantic metric (LaBSE) is not valid for this task (§4.9). Native-speaker ratings of a stratified sample per tier and ratio bin are the most important next step, and they are needed to test H7 properly.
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
