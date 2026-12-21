# Step 1 — Evaluator

Classifier metrics implemented from scratch with numpy only — no `sklearn.metrics`. Part of an FDE study journey: each step closes with a public proof that the concept was built, tested, and can be explained without notes.

## What's here

- `evaluator.py` — confusion matrix, precision, recall, F1, precision@k, recall@k
- `test_evaluator.py` — self-check tests (run with pytest or directly: `python test_evaluator.py`)
- `lead_data.py` — synthetic dataset: 40 messages with classifier scores and true labels
- `leakage.py` — experiment on data leakage and overfitting

## Run it

```
pip install -r requirements.txt
python test_evaluator.py
```

## Experiments

**A — Threshold and cost.** For thresholds 0.1–0.9, compute precision/recall/F1 on the lead dataset, then choose the threshold that minimizes total cost under asymmetric error costs (FP = 5, FN = 80). The cost-optimal threshold is not the F1-optimal one — the experiment shows why.

**B — Leakage.** Fit polynomials of degrees 1, 4, and 12 on noisy data, evaluating both on the training set (leaky) and on a held-out test set (honest). The degree-12 model reaches ~0 train error and explodes on test: evaluating on train is leakage, and accuracy alone lies.

## Concepts covered

Confusion matrix, precision/recall tradeoff, F1 as harmonic mean, ranking metrics (precision@k, recall@k), threshold selection under asymmetric costs, train/test splits, data leakage, bias–variance tradeoff.

## References

- [Precision vs Recall](https://outcomeschool.com/blog/precision-vs-recall)
- [How does a confusion matrix work?](https://outcomeschool.com/blog/confusion-matrix)
- [Why do we split data into train, validation, and test sets?](https://outcomeschool.com/blog/train-validation-test-split)
- [How does the Bias-Variance Tradeoff work?](https://outcomeschool.com/blog/bias-variance-tradeoff)
- [What are Logits in Machine Learning?](https://outcomeschool.com/blog/logits-in-machine-learning)
- [What is the Softmax Function and How Does It Work?](https://outcomeschool.com/blog/softmax-function)
- Roadmap: [Forward Deployed Engineer Roadmap](https://github.com/amitshekhariitbhu/forward-deployed-engineer-roadmap)
