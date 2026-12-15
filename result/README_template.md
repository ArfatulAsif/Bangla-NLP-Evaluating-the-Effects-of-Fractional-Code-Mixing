# Results

All numbers, tables and figures here are produced by code:

```
result/evaluate.py  ->  result/metrics/*.csv          (one row per test sentence × direction × system)
result/analysis.py  ->  result/tables/*.csv|md, result/figures/*.png, result/analysis_summary.json
result/build_readme.py  ->  this README (the tables below are pasted from result/tables/)
```

Test set: **955 sentences** (186 / 178 / 199 / 219 / 173 in tiers 1–5; 397 / 351 / 161 / 46 in ratio bins 1–20 / 21–40 / 41–60 / 60%+, measured on the mixed-script source C4). Every sentence is translated by every system in every trained direction: 14 for NLLB and BanglaT5, 8 for ByT5. CIs are 95% bootstrap intervals (2,000 resamples). ▲ / ▼ mark a Holm-corrected Wilcoxon p < 0.05 with English helping / hurting.

{{BODY}}
