# Does a Little English Help or Hurt? Graded Code-Mixing in Banglish → Sylheti MT

Code, data curation, models, results and paper for **SylMix-9**: a nine-view parallel benchmark that translates code-mixed Bangla into Sylheti with a controlled amount of English (1–5 inserted words; 1–20 / 21–40 / 41–60 / 60%+ English-token ratio). The study tests whether English words act as **anchors** or as **noise**.

**→ Read the paper: [research_paper/README.md](research_paper/README.md)**  ·  **Results: [result/README.md](result/README.md)**

## Repository map

```
data/
  dataset.xlsx                  original workbook: 5 sheets (One..Five Word) x 1,000 rows x 9 views
  processed/                    curated data, quality log + summary (generated)
research/                       proposal, novelty report, source-paper list (input documents)
modeling/                       data curation, models, training  -> reports/ (all modeling graphs)
inference/                      test-set prediction + CLI translator -> outputs/
result/                         evaluation + analysis -> metrics/, tables/, figures/, README (results)
research_paper/                 the full paper (README.md)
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
# translate your own sentence
python inference/translate.py --model nllb600m --src C3 --tgt C6 --text "tumi amake ajke math porate parbe na"
```

Hardware used: one RTX 3050 laptop GPU (4 GB). Checkpoints go to `CODEMIX_CKPT_DIR` (default `~/codemix_checkpoints`, outside this OneDrive-synced folder).
