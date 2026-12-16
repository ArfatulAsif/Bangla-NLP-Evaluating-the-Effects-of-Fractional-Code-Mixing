# Does a Little English Help or Hurt? Graded Code-Mixing in Banglish → Sylheti MT

Code, data curation, models, results and paper for **SylMix-9**: a nine-view parallel benchmark that translates code-mixed Bangla into Sylheti with a controlled amount of English (1–5 inserted words; 1–20 / 21–40 / 41–60 / 60%+ English-token ratio). The study tests whether English words act as **anchors** or as **noise**.

**→ Read the paper: [research_paper/README.md](research_paper/README.md)**  ·  **Results: [result/README.md](result/README.md)**

## Headline findings

Fine-tuned NLLB-200 600M, BanglaT5 and ByT5-small were evaluated on 955 held-out sentences × up to 14 directions. Main model: BanglaT5, chosen by dev score.

1. **English in a Bangla-script source is noise, not an anchor.** We compare the same sentence with and without English. In the subword models, the code-mixed version loses about 9 chrF++ into Sylheti, and the loss grows with the English ratio: −4.7 at 1–20%, −8.8 at 21–40%, −18.8 at 41–60% and −21.2 at 60%+.
2. **The cost is local.** The words that English replaced are recovered about 22 pp less often, while the surrounding Sylheti words are unaffected (±1.4 pp).
3. **The cost is mostly lost copyable information.** It is largest where Sylheti keeps the Standard Bangla word, so the clean source could simply be copied, and English does not push outputs back to Standard Bangla.
4. **English is an anchor only in one case.** NLLB, the multilingual model, gains +1.5 (up to +6 at 1–2 English words) when the English sits in otherwise noisy romanized Bangla.
5. **The target script decides copy vs translate.** Into romanized Sylheti, 25–40% of English words are left untranslated. Into Bangla-script Sylheti, almost none are.
6. **Architecture matters.** The byte-level ByT5 is the best model on every copy-and-edit direction (e.g. Standard Bangla → Sylheti 81.4). English costs it three times as much (−29), because it cannot translate English words into Bangla script.
7. **Per-word-count curves in graded datasets can mislead.** The 1–5-word tiers differ in more than their English, and a clean-source control shows it. Ratio bins and within-sentence differences avoid this confound.

The results and the paper are generated: `result/analysis.py` writes every table and figure, and `result/build_readme.py` pastes the tables into `result/README.md` and `research_paper/README.md`, which are built from their templates.

## Repository map

```
data/
  dataset.xlsx                  original workbook: 5 sheets (One..Five Word) x 1,000 rows x 9 views
  processed/                    curated data, quality log + summary (generated)
research/                       proposal, novelty report, source-paper list (input documents)
modeling/                       data curation, models, training  -> reports/ (all modeling graphs)
inference/                      test-set prediction + CLI translator -> outputs/
result/                         evaluation + analysis -> metrics/, tables/, figures/, README (results)
research_paper/                 the full paper (README.md, built from paper_template.md)
run_pipeline.py                 runs everything end to end
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt           # plus a CUDA build of PyTorch
python run_pipeline.py                     # data -> train (3 models) -> predict -> evaluate -> analysis
# or stage by stage
python modeling/data_prep.py
python modeling/train.py --model nllb600m
python inference/predict_test.py --model nllb600m
python result/evaluate.py
python result/analysis.py
python result/build_readme.py              # rebuild result/README.md and research_paper/README.md
# translate your own sentence
python inference/translate.py --model nllb600m --src C3 --tgt C6 --text "tumi amake ajke math porate parbe na"
```

Hardware used: one RTX 3050 laptop GPU (4 GB). Checkpoints go to `CODEMIX_CKPT_DIR` (default `~/codemix_checkpoints`, outside this OneDrive-synced folder).
