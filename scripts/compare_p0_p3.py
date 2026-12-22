"""Evaluate already-scored, held-out examples from a multilabel benchmark."""

import argparse
import csv
from collections import defaultdict
from statistics import mean, stdev

from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


MODELS = ("P0", "P1", "P2", "P3")
FIELDS = ("example_id", "fold", "function_id", "label", *MODELS)


def read_scores(stream):
    reader = csv.DictReader(stream)
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("Expected columns: " + ",".join(FIELDS))
    folds = {}
    seen = set()
    groups = defaultdict(list)
    for line, row in enumerate(reader, 2):
        if None in row or any(not (row[key] or "").strip() for key in FIELDS):
            raise ValueError(f"Line {line}: incomplete or extra fields")
        example, fold, function = (row[key].strip() for key in FIELDS[:3])
        if folds.setdefault(example, fold) != fold:
            raise ValueError(f"Line {line}: example occurs in multiple folds")
        if (example, function) in seen:
            raise ValueError(f"Line {line}: duplicate example and function")
        seen.add((example, function))
        scores = [float(row[name]) for name in MODELS]
        if row["label"] not in ("0", "1") or not all(0 <= p <= 1 for p in scores):
            raise ValueError(f"Line {line}: expected binary label and probabilities in [0, 1]")
        groups[fold, function].append((int(row["label"]), *scores))
    all_folds = set(folds.values())
    functions = {function for _, function in groups}
    if not groups or len(groups) != len(all_folds) * len(functions):
        raise ValueError("Each fold must contain the same nonempty set of functions")
    return groups


def summarize(groups):
    by_fold = defaultdict(list)
    for (fold, function), rows in groups.items():
        labels, *predictions = zip(*rows)
        if len(set(labels)) != 2:
            raise ValueError(f"Fold {fold}, function {function}: both classes required")
        for model, scores in zip(MODELS, predictions):
            by_fold[fold, model, "AUROC"].append(roc_auc_score(labels, scores))
            by_fold[fold, model, "AP"].append(average_precision_score(labels, scores))
            decisions = [p >= 0.5 for p in scores]
            by_fold[fold, model, "F1"].append(f1_score(labels, decisions))

    folds = sorted({fold for fold, _ in groups})
    print(f"{len(folds)} folds, {len(groups) // len(folds)} functions per fold")
    print("Equal weight per function, then per fold. F1 threshold = 0.5")
    print("Model  Metric   Mean      Fold SD   Difference vs P0")
    for model in MODELS:
        for metric in ("AUROC", "AP", "F1"):
            values = [mean(by_fold[f, model, metric]) for f in folds]
            reference = [mean(by_fold[f, "P0", metric]) for f in folds]
            delta = mean(a - b for a, b in zip(values, reference))
            sd = f"{stdev(values):.4f}" if len(values) > 1 else "n/a"
            print(f"{model:6} {metric:8} {mean(values):.4f}    {sd:9} {delta:+.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", help="CSV with columns " + ",".join(FIELDS))
    args = parser.parse_args()
    try:
        with open(args.scores, encoding="utf-8-sig", newline="") as stream:
            summarize(read_scores(stream))
    except (OSError, ValueError) as error:
        parser.error(str(error))
