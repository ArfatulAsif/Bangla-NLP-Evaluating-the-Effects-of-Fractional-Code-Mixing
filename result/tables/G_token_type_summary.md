| pair          | family                         | level                        | NLLB-200 600M (LoRA)   | BanglaT5 (full FT)   | ByT5-small (full FT)   |
|:--------------|:-------------------------------|:-----------------------------|:-----------------------|:---------------------|:-----------------------|
| C4 vs C1 → C6 | POS of English words           | only nouns                   | -8.0 [-9.4, -6.6]      | -8.0 [-9.4, -6.7]    | -27.0 [-28.6, -25.1]   |
| C4 vs C1 → C6 | POS of English words           | includes adj./adv. (no verb) | -9.7 [-11.2, -8.3]     | -10.3 [-12.1, -8.6]  | -29.3 [-31.2, -27.6]   |
| C4 vs C1 → C6 | POS of English words           | includes a verb              | -12.3 [-15.1, -9.7]    | -10.3 [-13.7, -7.8]  | -32.2 [-35.4, -29.0]   |
| C4 vs C1 → C6 | POS of English words           | function words / other       | -7.0 [-11.9, -2.2]     | -9.9 [-14.9, -5.1]   | -28.8 [-34.4, -23.1]   |
| C4 vs C1 → C6 | loanword status                | fresh switch                 | -9.5 [-10.4, -8.4]     | -9.4 [-10.5, -8.4]   | -29.0 [-30.2, -27.8]   |
| C4 vs C1 → C6 | loanword status                | established loanword         | -6.4 [-10.5, -2.3]     | -7.7 [-12.0, -3.8]   | -24.0 [-28.4, -19.9]   |
| C4 vs C1 → C6 | span structure (tiers ≥ 2)     | one contiguous span          | -14.7 [-19.1, -10.1]   | -13.9 [-18.0, -9.8]  | -41.8 [-46.6, -37.4]   |
| C4 vs C1 → C6 | span structure (tiers ≥ 2)     | scattered switches           | -10.2 [-11.2, -9.1]    | -10.3 [-11.4, -9.3]  | -30.4 [-31.6, -29.1]   |
| C4 vs C1 → C6 | position of first English word | sentence-initial             | -10.0 [-11.4, -8.6]    | -10.1 [-11.4, -8.8]  | -29.3 [-30.9, -27.8]   |
| C4 vs C1 → C6 | position of first English word | medial                       | -8.3 [-9.8, -6.8]      | -8.0 [-9.4, -6.7]    | -28.1 [-30.1, -26.1]   |
| C4 vs C1 → C6 | position of first English word | sentence-final               | -8.4 [-13.8, -3.5]     | -11.2 [-17.0, -6.5]  | -26.7 [-32.7, -21.9]   |
| C3 vs C2 → C6 | POS of English words           | only nouns                   | 1.6 [0.1, 3.1]         | -0.5 [-2.2, 1.0]     | -19.1 [-20.8, -17.5]   |
| C3 vs C2 → C6 | POS of English words           | includes adj./adv. (no verb) | 1.3 [-0.3, 3.0]        | -0.4 [-2.1, 1.4]     | -21.8 [-23.5, -20.3]   |
| C3 vs C2 → C6 | POS of English words           | includes a verb              | 1.7 [-1.2, 4.7]        | -1.1 [-3.3, 1.3]     | -22.2 [-25.4, -19.0]   |
| C3 vs C2 → C6 | POS of English words           | function words / other       | 2.4 [-0.7, 6.1]        | 0.7 [-3.9, 5.4]      | -22.3 [-27.6, -16.9]   |
| C3 vs C2 → C6 | loanword status                | fresh switch                 | 1.5 [0.4, 2.6]         | -0.6 [-1.7, 0.5]     | -21.1 [-22.1, -20.0]   |
| C3 vs C2 → C6 | loanword status                | established loanword         | 2.1 [-1.5, 5.6]        | 2.6 [-0.4, 5.5]      | -13.7 [-17.8, -9.5]    |
| C3 vs C2 → C6 | span structure (tiers ≥ 2)     | one contiguous span          | -2.1 [-7.4, 2.9]       | 1.7 [-3.0, 6.4]      | -31.0 [-35.7, -26.7]   |
| C3 vs C2 → C6 | span structure (tiers ≥ 2)     | scattered switches           | 0.7 [-0.4, 2.0]        | -0.9 [-2.0, 0.1]     | -21.5 [-22.8, -20.4]   |
| C3 vs C2 → C6 | position of first English word | sentence-initial             | 1.8 [0.4, 3.2]         | -0.7 [-2.1, 0.8]     | -21.3 [-22.7, -19.8]   |
| C3 vs C2 → C6 | position of first English word | medial                       | 1.5 [-0.2, 3.2]        | 0.2 [-1.4, 2.0]      | -20.2 [-21.9, -18.3]   |
| C3 vs C2 → C6 | position of first English word | sentence-final               | -4.4 [-9.1, 1.0]       | -5.1 [-10.2, -0.0]   | -18.9 [-23.3, -14.5]   |
