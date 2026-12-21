# Experiment B — Leakage

Polynomial fits of degrees 1, 4, and 12 on 40 noisy points of a sine curve (`leakage.py`). Train/test split 70/30, shuffled with a fixed seed (42) **before** any fitting — the x values come sorted, so cutting in order would turn the test set into extrapolation instead of an honest holdout.

| degree | train error (MSE) | test error (MSE) |
|---|---|---|
| 1 | 0.2268 | 0.2876 |
| 4 | 0.0377 | **0.1188** |
| 12 | **0.0189** | 18.5277 |

## Where exactly is the leakage in evaluating on train?

The leakage is not the degree — it is evaluating the model on the same data it was fit on. Train error measures memory, not learning: the model has already seen those answers. The degree-12 polynomial makes the lie dramatic (0.0189 on train, 18.53 on test — 155× worse than degree 4 where it counts), but the leakage exists at every degree: even degree 4 reports 0.0377 on train against an honest 0.1188. The fix is procedural: split the test set before fitting anything, and never let the model see those answers during adjustment.

## Which degree would you ship, and which number would you show a client?

Degree 4, and the number is the **test** error (0.1188) — never the train error. Degree 12 has the best train error in the table and would be the easiest to sell with that number; it is also the worst model here. Degree 1 errs on both (high bias: a line cannot represent the curve). Degree 4 is complex enough for the curve and simple enough not to memorize the noise.

## Why do LLM evals need a case set the system never saw during prompt tuning?

For the same reason. If you tune a prompt while looking at the same cases you evaluate on, the prompt memorizes those cases — like degree 12 memorized the noise — and the score rises without the system actually improving. Evaluation cases must be a separate set the system never saw during tuning; otherwise the eval measures memory, not quality.

## Why accuracy alone lies

Accuracy counts every correct answer equally, including the easy majority. A classifier that always says "no" on a dataset with 99 negatives and 1 positive scores 99% accuracy and recall 0 — it never finds the one case that matters. That is why the evaluator in Part 1 reports precision, recall, and F1 alongside accuracy: accuracy alone cannot distinguish a useful system from a lazy one.
