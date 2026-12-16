| system               | outcome           | direction     |   ΔR² count (%) |   ΔR² ratio (%) |   unique count (%) |   unique ratio (%) | better by AIC    |
|:---------------------|:------------------|:--------------|----------------:|----------------:|-------------------:|-------------------:|:-----------------|
| NLLB-200 600M (LoRA) | absolute chrF++   | C3->C6        |            1.44 |            1.77 |               0.00 |               0.33 | ratio            |
| NLLB-200 600M (LoRA) | absolute chrF++   | C3->C8        |           12.12 |           11.81 |               0.80 |               0.49 | count            |
| NLLB-200 600M (LoRA) | absolute chrF++   | C3->C9        |            6.86 |            7.27 |               0.20 |               0.61 | ratio            |
| NLLB-200 600M (LoRA) | absolute chrF++   | C4->C7        |            4.16 |            5.26 |               0.01 |               1.12 | ratio            |
| NLLB-200 600M (LoRA) | absolute chrF++   | C4->C6        |            4.62 |            4.60 |               0.23 |               0.22 | tie (|ΔAIC| ≤ 2) |
| NLLB-200 600M (LoRA) | Δ vs clean source | C3 vs C2 → C6 |            1.06 |            1.40 |               0.01 |               0.35 | ratio            |
| NLLB-200 600M (LoRA) | Δ vs clean source | C3 vs C2 → C8 |           16.75 |           15.60 |               1.54 |               0.38 | count            |
| NLLB-200 600M (LoRA) | Δ vs clean source | C4 vs C1 → C6 |            8.11 |            8.09 |               0.41 |               0.38 | tie (|ΔAIC| ≤ 2) |
| NLLB-200 600M (LoRA) | Δ vs clean source | C4 vs C1 → C8 |           13.11 |           15.48 |               0.02 |               2.38 | ratio            |
| BanglaT5 (full FT)   | absolute chrF++   | C3->C6        |            2.72 |            2.79 |               0.11 |               0.18 | tie (|ΔAIC| ≤ 2) |
| BanglaT5 (full FT)   | absolute chrF++   | C3->C8        |           10.82 |            9.74 |               1.22 |               0.14 | count            |
| BanglaT5 (full FT)   | absolute chrF++   | C3->C9        |            5.45 |            5.47 |               0.28 |               0.30 | tie (|ΔAIC| ≤ 2) |
| BanglaT5 (full FT)   | absolute chrF++   | C4->C7        |            4.28 |            5.35 |               0.00 |               1.08 | ratio            |
| BanglaT5 (full FT)   | absolute chrF++   | C4->C6        |            6.34 |            7.07 |               0.06 |               0.79 | ratio            |
| BanglaT5 (full FT)   | Δ vs clean source | C3 vs C2 → C6 |            0.46 |            0.29 |               0.18 |               0.02 | tie (|ΔAIC| ≤ 2) |
| BanglaT5 (full FT)   | Δ vs clean source | C3 vs C2 → C8 |           14.55 |           11.64 |               2.91 |               0.00 | count            |
| BanglaT5 (full FT)   | Δ vs clean source | C4 vs C1 → C6 |           10.57 |           11.43 |               0.19 |               1.05 | ratio            |
| BanglaT5 (full FT)   | Δ vs clean source | C4 vs C1 → C8 |            5.98 |            5.85 |               0.36 |               0.22 | tie (|ΔAIC| ≤ 2) |
| ByT5-small (full FT) | absolute chrF++   | C3->C6        |           18.75 |           19.18 |               0.81 |               1.23 | ratio            |
| ByT5-small (full FT) | absolute chrF++   | C3->C8        |           19.83 |           21.05 |               0.56 |               1.79 | ratio            |
| ByT5-small (full FT) | absolute chrF++   | C3->C9        |            7.54 |            7.15 |               0.61 |               0.22 | count            |
| ByT5-small (full FT) | absolute chrF++   | C4->C7        |            3.77 |            4.69 |               0.00 |               0.92 | ratio            |
| ByT5-small (full FT) | absolute chrF++   | C4->C6        |           22.35 |           24.27 |               0.38 |               2.30 | ratio            |
| ByT5-small (full FT) | Δ vs clean source | C3 vs C2 → C6 |           15.69 |           15.78 |               0.79 |               0.89 | tie (|ΔAIC| ≤ 2) |
| ByT5-small (full FT) | Δ vs clean source | C3 vs C2 → C8 |           21.68 |           20.11 |               2.03 |               0.47 | count            |
| ByT5-small (full FT) | Δ vs clean source | C4 vs C1 → C6 |           21.88 |           23.59 |               0.42 |               2.13 | ratio            |
