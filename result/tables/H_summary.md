| system               | direction   |   dialect-marker recall (%) |   Standard-Bangla leakage (%) |   identity collapse (%) |
|:---------------------|:------------|----------------------------:|------------------------------:|------------------------:|
| NLLB-200 600M (LoRA) | C1->C6      |                        56.9 |                          23.3 |                     4.5 |
| NLLB-200 600M (LoRA) | C2->C6      |                        53.8 |                          13.2 |                     1.2 |
| NLLB-200 600M (LoRA) | C3->C6      |                        53.5 |                          12.2 |                     0.7 |
| NLLB-200 600M (LoRA) | C4->C6      |                        56.3 |                          23.2 |                     2.0 |
| NLLB-200 600M (LoRA) | C5->C6      |                        26.2 |                          13.0 |                     0.5 |
| NLLB-200 600M (LoRA) | C2->C8      |                        38.2 |                          32.8 |                     3.1 |
| NLLB-200 600M (LoRA) | C3->C8      |                        42.4 |                          31.9 |                     0.3 |
| NLLB-200 600M (LoRA) | C1->C8      |                        45.1 |                          14.0 |                     0.2 |
| NLLB-200 600M (LoRA) | C4->C8      |                        45.4 |                          13.8 |                     0.0 |
| BanglaT5 (full FT)   | C1->C6      |                        60.8 |                          20.9 |                     3.5 |
| BanglaT5 (full FT)   | C2->C6      |                        58.2 |                          12.7 |                     1.3 |
| BanglaT5 (full FT)   | C3->C6      |                        58.1 |                          12.2 |                     1.0 |
| BanglaT5 (full FT)   | C4->C6      |                        60.4 |                          20.2 |                     1.4 |
| BanglaT5 (full FT)   | C5->C6      |                        28.1 |                           8.9 |                     0.1 |
| BanglaT5 (full FT)   | C2->C8      |                        40.2 |                          31.3 |                     2.7 |
| BanglaT5 (full FT)   | C3->C8      |                        44.6 |                          29.6 |                     0.0 |
| BanglaT5 (full FT)   | C1->C8      |                        46.2 |                          12.2 |                     0.0 |
| BanglaT5 (full FT)   | C4->C8      |                        46.7 |                          11.7 |                     0.0 |
| ByT5-small (full FT) | C1->C6      |                        60.9 |                          19.2 |                     3.1 |
| ByT5-small (full FT) | C2->C6      |                        54.4 |                          15.3 |                     1.5 |
| ByT5-small (full FT) | C3->C6      |                        52.5 |                          15.2 |                     0.0 |
| ByT5-small (full FT) | C4->C6      |                        59.1 |                          19.5 |                     0.0 |
| ByT5-small (full FT) | C2->C8      |                        41.2 |                          29.2 |                     3.1 |
| ByT5-small (full FT) | C3->C8      |                        44.8 |                          30.5 |                     0.0 |
