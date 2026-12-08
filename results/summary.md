| Method | Unseen A | Unseen B | Unseen C | Unseen D | **Mean acc** | Mean AUC | Source-val acc |
|---|---|---|---|---|---|---|---|
| Baseline CNN (ERM) | 1.000 | 0.557 | 0.925 | 0.510 | **0.748** | 0.984 | 0.993 |
| + DIP harmonisation | 0.993 | 0.953 | 0.904 | 0.608 | **0.864** | 0.986 | 0.993 |
| + scanner augmentation | 0.994 | 0.910 | 0.995 | 0.815 | **0.928** | 0.991 | 0.988 |
| + MixStyle + DANN | 0.989 | 0.931 | 0.999 | 0.839 | **0.939** | 0.990 | 0.981 |
| + test-time adaptation (full ADG) | 0.989 | 0.956 | 1.000 | 0.926 | **0.968** | 0.993 | 0.981 |
