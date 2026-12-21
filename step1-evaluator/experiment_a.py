from lead_data import SCORES, LABELS
from evaluator import evaluate

for limiar in [i / 10 for i in range(1, 10)]:
    preds = [1 if score >= limiar else 0 for score in SCORES]
    r = evaluate(LABELS, preds)
    custo = 5 * r["fp"] + 80 * r["fn"]
    print({
        "limiar": limiar,
        "precision": r["precision"],
        "recall": r["recall"],
        "f1": r["f1"],
        "fp": r["fp"],
        "fn": r["fn"],
        "custo": custo,
    })
