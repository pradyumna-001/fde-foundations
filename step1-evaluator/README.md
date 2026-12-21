# Step 1 — Evaluator (ML Foundations)

Build the ruler with your own hands: classifier metrics implemented from scratch, numpy only. No `sklearn.metrics` — the tests in `test_evaluator.py` are the self-check; they do not contain the solution.

## Part 1 — The evaluator (from scratch, numpy only)

In `evaluator.py`, implement:

1. `confusion_matrix(y_true, y_pred)` → returns `(tp, fp, fn, tn)` as integers.
2. `precision(tp, fp)`, `recall(tp, fn)`, `f1(p, r)` → floats; define the zero-denominator behavior (return 0.0 and document why).
3. `evaluate(y_true, y_pred)` → dict with tp/fp/fn/tn, precision, recall, f1 and accuracy.
4. `precision_at_k(relevant, k)` and `recall_at_k(relevant, total_relevant, k)` — the bridge to RAG: `relevant` is a 0/1 list in the order the system returned the documents.

Run `python test_evaluator.py` (or `python -m pytest test_evaluator.py -v`) until everything is green. If you are stuck for more than 15 minutes on one function, go back to paper: draw the 2x2 matrix and derive the formula again before looking at any hint.

## Part 2 — Threshold and cost

`lead_data.py` holds 40 WhatsApp messages from a motorcycle store, each with a `score` (0–1, output of a hypothetical classifier) and the true label `hot_lead` (1 = it really was a lead).

**Experiment A:**

1. For thresholds from 0.1 to 0.9 (step 0.1), compute precision, recall and F1 with your evaluator.
2. Build the table and answer in writing:
   - Which threshold maximizes F1?
   - Suppose an FP costs R$5 (salesperson time answering someone who won't buy) and an FN costs R$80 (a lost lead who would have closed a sale). Which threshold minimizes the total cost `5*FP + 80*FN`? Is it the same as the max-F1 one? Why?
   - Write the sentence you would say to the store owner explaining the threshold choice without using the words "precision" and "recall".

## Part 3 — The leakage experiment

**Experiment B** (in `leakage.py`, skeleton ready):

1. Generate the noisy curve points with `generate_data()` (40 points, fixed seed — few on purpose: this is the scenario where a high degree memorizes the noise and the test error explodes).
2. Fit a high-degree polynomial (e.g. 12) **and evaluate it on the same training set**. Note the error.
3. Now split train/test (70/30) **before** fitting, fit on train only and evaluate on test. Note the error.
4. Repeat with degrees 1 and 4. Build the degree x train-error x test-error table.
5. Answer in writing: where is the leakage in step 2? Which degree would you ship to a client, and which number would you show them — train or test? Connect it to FinAgent: why do its evals need a case set the system never saw during prompt tuning?

## Public proof (closes Step 1)

This repo with:

- `evaluator.py` + `test_evaluator.py` green;
- the Experiment A table and its three answers;
- the Experiment B table and its answers;
- a final paragraph: "what I would explain to a client about why accuracy alone lies" (use the lazy-classifier example: 99% accuracy, zero recall).

Exit criterion: explain the precision/recall threshold, leakage and overfitting in your own words, without reading.

## Reference readings

- [Precision vs Recall](https://outcomeschool.com/blog/precision-vs-recall)
- [How does a confusion matrix work?](https://outcomeschool.com/blog/confusion-matrix)
- [Why do we split data into train, validation, and test sets?](https://outcomeschool.com/blog/train-validation-test-split)
- [How does the Bias-Variance Tradeoff work?](https://outcomeschool.com/blog/bias-variance-tradeoff)
- [What are Logits in Machine Learning?](https://outcomeschool.com/blog/logits-in-machine-learning)
- [What is the Softmax Function and How Does It Work?](https://outcomeschool.com/blog/softmax-function)
- Roadmap: [Forward Deployed Engineer Roadmap](https://github.com/amitshekhariitbhu/forward-deployed-engineer-roadmap) — Step 1: AI and Machine Learning Essentials

## Hints (only if truly stuck)

- TP/FP/FN/TN: the first word says whether the system was right (True/False); the second, what it predicted (Positive/Negative).
- Precision reads the **row** of the system's "yes": TP/(TP+FP). Recall reads the **column** of real "yes": TP/(TP+FN).
- precision@k: of the first k documents returned, how many were relevant. recall@k: of all relevant items that exist, how many appeared in the first k.
- In Experiment B, if the degree-12 test error does not explode, increase the noise or reduce the training points — the phenomenon you want is train error ~0 with high test error.
