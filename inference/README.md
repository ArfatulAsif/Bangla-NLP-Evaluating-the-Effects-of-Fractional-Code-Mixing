# Inference / test

Scripts that run trained SylMix-9 models. Training lives in [../modeling](../modeling); scoring and analysis in [../result](../result).

| Script | What it does |
|---|---|
| [predict_test.py](predict_test.py) | Translates the held-out **test split** (955 sentences) in every evaluation direction and writes `outputs/<model>__<run>/predictions.csv` |
| [translate.py](translate.py) | Translates your own sentence(s) from any source view into one or all Sylheti views |

## The nine views

| ID | View | Script | English? |
|---|---|---|---|
| C1 | Standard Bangla | Bangla | no |
| C2 | Romanized Bangla | Latin | no |
| C3 | Code-mixed Banglish | Latin | yes |
| C4 | Code-mixed Bangla | Bangla + Latin | yes |
| C5 | Standard English (silver) | Latin | all |
| C6 | Sylheti | Bangla | no |
| C7 | Code-mixed Sylheti | Bangla + Latin | yes |
| C8 | Romanized Sylheti | Latin | no |
| C9 | Code-mixed Romanized Sylheti | Latin | yes |

One model serves every direction. The source is prefixed with a control tag `[Cs->Ct]` naming the source and target views. For NLLB, the language code is set from the script (`ben_Beng` / `eng_Latn`).

## Usage

```bash
# activate the environment that has requirements.txt installed, then from the repo root:

# 1) your own sentences
python inference/translate.py --model nllb600m --src C3 --tgt C6 --text "tumi amake ajke math porate parbe na"
python inference/translate.py --model nllb600m --src C4 --tgt C7 --text "আজ news এ দেখলাম যে tomorrow weather নাকি খারাপ থাকবে"
python inference/translate.py --model nllb600m --src C3 --all_targets --text "Teacher aj new topic niye discuss korlen"
python inference/translate.py --model banglat5 --src C3 --tgt C9 --file in.txt --out out.txt

# 2) the full test grid (what result/ evaluates)
python inference/predict_test.py --model nllb600m
python inference/predict_test.py --model banglat5
python inference/predict_test.py --model byt5small     # 8 analysis directions
python inference/predict_test.py --model copy          # copy baseline: the source, unchanged
```

Checkpoints are read from `CODEMIX_CKPT_DIR` (default `~/codemix_checkpoints/<model>__multiview/best`). They are kept outside the OneDrive-synced repository because they are large. NLLB is stored as a LoRA adapter of about 70 MB; BanglaT5 and ByT5 are full models of about 1 GB each.

Example output of the main model (BanglaT5), for the dataset's own example sentence:

```
$ python inference/translate.py --model banglat5 --src C3 --all_targets --text "tumi amake ajke math porate parbe na"
C3->C6   তুমি আমারে আজ গণিত পড়াইতে ফারতায় নায়
C3->C7   তুমি আমারে আজ math পড়াইতে ফারতায় নায়
C3->C8   Tumi amare aij math foraita fartay nay
C3->C9   Tumi amare aij math foraita fartay nay
```

The reference for C8 has *gonit*. The model translates *math* when the output is in Bangla script (C6) but copies it when the output shares the Latin script (C8). This is the main English-handling error measured in [../result/README.md](../result/README.md) §8.

## Decoding settings

| Model | Decoding | Max new tokens | Test-set time (all directions, RTX 3050) |
|---|---|---|---|
| NLLB-200 600M (LoRA) | beam 4 | 100 subwords | about 9 min (14 directions) |
| BanglaT5 | beam 4 | 136 subwords | about 41 min (14 directions) |
| ByT5-small | greedy | 512 bytes | about 13 min (8 directions) |

Some outputs are degenerate repetitions that run to the length limit. This affects at most 0.7% of outputs per direction for NLLB and BanglaT5 outside the English-source directions, and 2.1–2.5% for ByT5 from code-mixed sources. Romanized targets dominate BanglaT5's decoding time for this reason. The outputs are kept as produced, without re-decoding, and are scored as they are.

## Output format (`outputs/<model>__<run>/predictions.csv`)

`uid, tier, ratio_bin, en_ratio, n_en, n_words, direction, src_view, tgt_view, source, reference, hypothesis`

- `uid`: `T<tier>-<excel row>`, which points back to the row in `data/dataset.xlsx`
- `tier`: number of inserted English words (1–5)
- `ratio_bin`: English-token ratio bin of the code-mixed source (1–20%, 21–40%, 41–60%, 60%+)

`meta.json` records the decoding settings and the time each direction took.
