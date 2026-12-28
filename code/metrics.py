"""Correctness matching, uncertainty signals and calibration metrics."""
import json
import math
import re
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def is_correct(answer: str, possible_answers: str) -> bool:
    """PopQA protocol: correct if any gold answer/alias appears in the generation."""
    ans = f" {normalize(answer)} "
    golds = (normalize(g) for g in json.loads(possible_answers))
    return any(g and f" {g} " in ans for g in golds)


def agrees(answer: str, kg_objects: list[str]) -> bool:
    """LLM-KG agreement: some object returned by the KG appears in the closed-book answer."""
    return bool(kg_objects) and is_correct(answer, json.dumps(kg_objects))


def agreement(samples: list[str], greedy: str) -> float:
    """Self-consistency: fraction of samples equal to the greedy answer."""
    g = normalize(greedy)
    return sum(normalize(s) == g for s in samples) / len(samples)


def answer_entropy(samples: list[str]) -> float:
    """Entropy over exact-match answer clusters (lexical proxy; semantic entropy comes in CP2)."""
    counts = Counter(normalize(s) for s in samples)
    n = len(samples)
    return -sum(c / n * math.log(c / n) for c in counts.values())


def ece(conf, y, n_bins=10) -> float:
    conf, y = np.asarray(conf), np.asarray(y)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(y[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                     for b in range(n_bins) if (bins == b).any()))


def brier(conf, y) -> float:
    return float(np.mean((np.asarray(conf) - np.asarray(y)) ** 2))


def auroc(score, y) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, score)) if 0 < y.mean() < 1 else float("nan")
