# Banana Ripeness Model Comparison

| Metric | Baseline | Weighted-loss candidate |
|---|---:|---:|
| Accuracy | 0.7754 | 0.7923 |
| Macro-F1 | 0.7744 | 0.7925 |
| Weighted-F1 | 0.7718 | 0.7887 |

## Per-class recall

| Class | Baseline | Weighted-loss candidate |
|---|---:|---:|
| overripe | 0.925 | 0.953 |
| ripe | 0.762 | 0.721 |
| semi_ripe | 0.582 | 0.622 |
| unripe | 0.828 | 0.885 |

## Caveat

Both models were evaluated on the same test split, which has already informed model development. Treat these as development results, not an independent final performance estimate.
