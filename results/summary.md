| Method | Unseen A | Unseen B | Unseen C | Unseen D | **Mean acc** | Mean AUC | Source-val acc |
|---|---|---|---|---|---|---|---|
| Baseline CNN (ERM) | 1.000 | 0.557 | 0.925 | 0.510 | **0.748** | 0.984 | 0.993 |
| + DIP harmonisation | 0.993 | 0.953 | 0.904 | 0.608 | **0.864** | 0.986 | 0.993 |
| + scanner augmentation | - | 0.910 | - | 0.815 | **0.863** | 0.982 | 0.994 |
| + MixStyle + DANN | - | 0.931 | - | 0.839 | **0.885** | 0.980 | 0.988 |
| + test-time adaptation (full ADG) | - | 0.956 | - | 0.926 | **0.941** | 0.986 | 0.988 |
