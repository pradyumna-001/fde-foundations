# Experiment A — Threshold and cost

Using the evaluator from Part 1 on the synthetic lead dataset (`lead_data.py`, 40 messages, 19 real leads). Convention: predict 1 when `score >= threshold`. Cost model: a false positive costs R$5 (salesperson time answering someone who will not buy); a false negative costs R$80 (a real lead who never got an answer).

| threshold | precision | recall | F1 | FP | FN | cost (5·FP + 80·FN) |
|---|---|---|---|---|---|---|
| 0.1 | 0.475 | 1.000 | 0.644 | 21 | 0 | R$ 105 |
| 0.2 | 0.500 | 1.000 | 0.667 | 19 | 0 | R$ 95 |
| 0.3 | 0.543 | 1.000 | 0.704 | 16 | 0 | **R$ 80 (minimum)** |
| 0.4 | 0.567 | 0.895 | 0.694 | 13 | 2 | R$ 225 |
| 0.5 | 0.640 | 0.842 | **0.727 (maximum)** | 9 | 3 | R$ 285 |
| 0.6 | 0.700 | 0.737 | 0.718 | 6 | 5 | R$ 430 |
| 0.7 | 0.733 | 0.579 | 0.647 | 4 | 8 | R$ 660 |
| 0.8 | 0.800 | 0.421 | 0.552 | 2 | 11 | R$ 890 |
| 0.9 | 1.000 | 0.211 | 0.348 | 0 | 15 | R$ 1,200 |

## Which threshold maximizes F1?

0.5, with F1 = 0.727.

## Which threshold minimizes cost? Is it the same one? Why?

0.3, with a total cost of R$ 80. It is not the same threshold, and the difference is the point of this experiment.

F1 is the harmonic mean of precision and recall, so it weighs false positives and false negatives symmetrically. The cost model does not: a false negative costs 16× a false positive. At threshold 0.3, recall is 1.0 — no real lead is missed — paid for with 16 cheap false alarms (16 × R$5 = R$ 80). At the F1-optimal 0.5, three real leads slip through, and those three misses alone cost R$ 240. The threshold that looks worse on F1 is the one that makes money, because the metric and the business disagree about what an error costs.

The extreme makes it obvious: at 0.9, precision is a perfect 1.000 and the cost is the worst in the table (R$ 1,200). Perfect precision with recall 0.211 is a system that never errs because it almost never answers.

## The sentence for the store owner

"With this setting, no customer who messages the store goes unanswered — the salesperson just spends a few extra minutes glancing at conversations that will not turn into a sale."

## What I would ship

Threshold 0.3. When missing a positive costs far more than a false alarm, recall comes first, and the threshold is where that decision lives — not in the model, but in the cost of each kind of mistake.
