# Step 1 — Instructions

Work through the parts in order. Run the tests after each function: they are your immediate feedback.

## Part 1 — Implement the evaluator

Open `evaluator.py`. Every function raises `NotImplementedError`; replace each one with your implementation, numpy only.

1. **`confusion_matrix(y_true, y_pred)`** — count tp, fp, fn, tn. Everything else reads from this, so it comes first. Test: `test_confusion_matrix_paper_example`.
2. **`precision(tp, fp)`** and **`recall(tp, fn)`** — the two ratios, returning 0.0 when the denominator is zero. Tests: `test_precision_recall_of_the_example`, `test_zero_denominator`.
3. **`f1(p, r)`** — harmonic mean; 0.0 when p + r == 0. Test: `test_f1_is_harmonic_mean`.
4. **`evaluate(y_true, y_pred)`** — assemble the dict: tp, fp, fn, tn, precision, recall, f1, accuracy. Tests: `test_lazy_classifier`, `test_evaluate_full`.
5. **`precision_at_k(relevant, k)`** and **`recall_at_k(relevant, total_relevant, k)`** — ranking metrics over a 0/1 relevance list. Tests: `test_precision_at_k`, `test_recall_at_k`.

Done when: `python test_evaluator.py` prints 8/8.

Stuck more than 15 minutes on one function? Go back to paper: draw the 2x2 matrix and derive the formula before looking anything up.

## Part 2 — Experiment A: threshold and cost

Using `lead_data.py` (SCORES, LABELS) and your evaluator:

1. For thresholds 0.1, 0.2, ..., 0.9: predict 1 when score >= threshold, then compute precision, recall, F1.
2. Print a table: threshold | precision | recall | F1 | FP | FN | cost (5*FP + 80*FN).
3. Answer in writing (add to this repo as `experiment-a.md`):
   - Which threshold maximizes F1?
   - Which threshold minimizes cost? Is it the same one? Why?
   - One sentence explaining the threshold choice to a non-technical store owner, without the words "precision" or "recall".

## Part 3 — Experiment B: leakage

Open `leakage.py` and complete the TODOs:

1. Implement `fit_and_evaluate` (np.polyfit + np.polyval + mean_squared_error).
2. In `main`: split train/test 70/30 **before** fitting anything.
3. For degrees 1, 4, 12: fit on train, then record train error (leaky evaluation) and test error (honest evaluation).
4. Print the table: degree | train error | test error.
5. Answer in writing (add as `experiment-b.md`):
   - Where exactly is the leakage in evaluating on train?
   - Which degree would you ship, and which number would you show a client?
   - Why do LLM evals need a case set the system never saw during prompt tuning?

## Closing the step

- Tests green (8/8), both experiment tables and answers committed.
- Final paragraph in `experiment-b.md` or the README: why accuracy alone lies (use the lazy classifier: 99% accuracy, zero recall).
- Exit check: explain the precision/recall threshold, leakage, and overfitting out loud, without reading. If you can, the step is closed.
