"""Calibration and final metrics. All labels are global IDs."""
from collections import Counter
import warnings

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)


def score(p):
    return 1.0 - p.max(axis=1).astype(np.float64)


def calibrate(y, p, ids, cfg):
    s = score(p)
    errors = ids[p.argmax(1)] != y
    n = int(errors.sum())
    m = len(y) - n
    info = dict(proxy_errors=n, proxy_correct=m)
    if min(n, m) < cfg["min_proxy_samples"]:
        warnings.warn("Sparse validation proxy, using validation false alarm budget")
        reference = s[~errors] if m else s
        t = np.quantile(reference, 1 - cfg["fallback_fpr"], method="higher")
        return float(t), dict(info, method="fallback_fpr", reference="correct" if m else "all")
    # Enumerate distinct cutoffs for strict score > threshold. In ascending
    # order J = fraction of correct below or equal - fraction of errors below or equal.
    values, index = np.unique(s, return_inverse=True)
    pos = np.bincount(index, weights=errors.astype(float)).cumsum()
    neg = np.bincount(index, weights=(~errors).astype(float)).cumsum()
    j = neg / m - pos / n
    best = np.flatnonzero(j == j.max())[-1]  # conservative tie break
    return float(values[best]), dict(info, method="youden_j", j=float(j[best]))


def normal(y, pred, names):
    ids = np.arange(len(names))
    benign = names.index("BENIGN")
    mask = y == benign
    pr, re, f, count = precision_recall_fscore_support(y, pred, labels=ids, average=None, zero_division=0)
    per_class = {name: dict(precision=float(pr[i]), recall=float(re[i]),
                            f1=float(f[i]), support=int(count[i]))
                 for i, name in enumerate(names)}
    result = dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f.mean()),
                  weighted_f1=float(np.average(f, weights=count)), per_class=per_class,
                  benign_false_positive_rate=float(np.mean(pred[mask] != benign)),
                  attack_detection_rate=float(np.mean(pred[~mask] != benign)))
    return result, confusion_matrix(y, pred, labels=ids), names


def zeroday(y, p, ids, names, held, threshold):
    unknown = y == names.index(held)
    s = score(p)
    flags = s > threshold
    pred = ids[p.argmax(1)]
    truth = np.where(unknown, -1, y)
    output = np.where(flags, -1, pred)
    labels = [*ids.tolist(), -1]
    titles = [names[i] for i in ids] + ["SUSPICIOUS"]
    counts = Counter(output[unknown].tolist())
    breakdown = {name: counts[i] for i, name in zip(labels, titles)}
    metrics = dict(
        auroc=float(roc_auc_score(unknown, s)),
        detection_rate=float(flags[unknown].mean()),
        false_alarm_rate=float(flags[~unknown].mean()),
        destination_breakdown=breakdown,
        destination_fractions={k: float(v / unknown.sum()) for k, v in breakdown.items()},
        open_set_macro_f1=float(f1_score(truth, output, labels=labels,
                                         average="macro", zero_division=0)),
        known_macro_f1=float(f1_score(y[~unknown], pred[~unknown], labels=ids,
                                      average="macro", zero_division=0)))
    return metrics, confusion_matrix(truth, output, labels=labels), titles

