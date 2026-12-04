# Evaluation

Produced by `receipt-cat eval` (seed 7, 36 months, 2278 transactions, L2 0.0001).

**Read this first.** Every number below comes from synthetic data made by this project's own generator, and the same author wrote both the generator and the model. The generator's merchants follow word patterns the features can pick up, so these scores say the pipeline works end to end; they do not predict accuracy on a real bank feed. The generator includes 2% label noise and some merchants whose category depends on the purchase, so 100% is not reachable.

## Held-out rows (random 25% split)

Train rows: 1708, test rows: 570.

| Model | Accuracy | Macro-F1 | ECE before T | ECE after T | NLL before | NLL after | T | Fit time |
|---|---|---|---|---|---|---|---|---|
| receipt-cat (numpy L-BFGS) | 95.8% | 0.938 | 0.045 | 0.014 | 0.244 | 0.229 | 0.822 | 1.43s |
| sklearn LogisticRegression (same features) | 96.3% | 0.947 | 0.049 | n/a | n/a | n/a | n/a | 0.32s |
| majority class (meals) | 19.1% | 0.018 | n/a | n/a | n/a | n/a | n/a | n/a |

## Held-out merchants (25% of merchants never seen in training)

Train rows: 1520, test rows: 758.

| Model | Accuracy | Macro-F1 | ECE before T | ECE after T | NLL before | NLL after | T | Fit time |
|---|---|---|---|---|---|---|---|---|
| receipt-cat (numpy L-BFGS) | 76.4% | 0.624 | 0.186 | 0.148 | 1.033 | 0.955 | 0.778 | 1.35s |
| sklearn LogisticRegression (same features) | 72.3% | 0.618 | 0.151 | n/a | n/a | n/a | n/a | 0.30s |
| majority class (meals) | 14.1% | 0.015 | n/a | n/a | n/a | n/a | n/a | n/a |

ECE is the expected calibration error of the top-class confidence (15 equal-width bins); lower is better. T is the temperature fitted on a 20% calibration split carved out of the training rows, never the test rows. The sklearn baseline (if run) uses the same TF-IDF features and the same L2 strength, so it checks the optimizer, not the features; its ECE is shown without temperature scaling. receipt-cat fits on 80% of the training rows (the other 20% choose T) while sklearn fits on all of them, so the two can differ by a few points in either direction.

On a single seed the gap between the two is noise-sized; the point of the row is that the from-scratch optimizer lands in the same place as a standard library.

## Active learning: uncertainty sampling vs random sampling

Start with 20 random labels from the training rows, then add 20 per round, chosen either as the rows with the lowest top-class probability (uncertainty) or at random. Retrain each round and score on the random-split test rows. Mean of 3 runs with different seeds.

| Labels | Uncertainty | Random |
|---|---|---|
| 20 | 51.7% | 51.7% |
| 40 | 57.8% | 64.7% |
| 60 | 64.7% | 72.0% |
| 80 | 68.1% | 76.4% |
| 100 | 74.3% | 80.5% |
| 140 | 83.3% | 84.2% |
| 200 | 90.9% | 86.1% |
| 260 | 94.8% | 89.8% |
| 300 | 95.3% | 90.6% |
| 400 | 96.0% | 92.7% |

Labels needed to reach a test accuracy:

| Target | Uncertainty | Random |
|---|---|---|
| 80.0% | 140 | 100 |
| 90.0% | 200 | 280 |
| 93.8% | 260 | not reached |

The last target is the full-training-set accuracy minus 2 points. Total eval time: 40s.
