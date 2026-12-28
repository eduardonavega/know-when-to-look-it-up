"""Utility-based decision policies: answer closed-book, query the KG, or abstain.

Final actions per question:
  CLOSED  = answer with the LLM alone (B1 answer), no KG query
  KG      = query the KG and answer with the retrieved facts as context
  ABSTAIN = give no answer (possibly after a KG query)
"""
from dataclasses import dataclass

import numpy as np

CLOSED, KG, ABSTAIN = "closed", "kg", "abstain"


@dataclass(frozen=True)
class Utility:
    reward: float = 1.0
    penalty: float = 1.0
    query_cost: float = 0.1

    def answer(self, p_correct: np.ndarray) -> np.ndarray:
        """Expected utility of answering when the answer is correct with probability p_correct."""
        p = np.asarray(p_correct, dtype=float)
        return p * self.reward - (1.0 - p) * self.penalty


@dataclass(frozen=True)
class Decisions:
    final: np.ndarray
    queried: np.ndarray


def two_stage(p_pre: np.ndarray, q_pre: np.ndarray, p_post: np.ndarray, u: Utility) -> Decisions:
    """Stage 1 (before querying) chooses answer / query / abstain; stage 2 answers with the KG or abstains.

    p_pre:  P(closed-book answer correct), from pre-query features
    q_pre:  P(KG-grounded answer correct), predicted before querying
    p_post: P(KG-grounded answer correct), after seeing the retrieval result
    """
    eu_answer = u.answer(p_pre)
    eu_query = np.maximum(u.answer(q_pre), 0.0) - u.query_cost
    first = np.select([(eu_answer >= eu_query) & (eu_answer >= 0.0), eu_query > 0.0],
                      [CLOSED, KG], default=ABSTAIN)
    queried = first == KG
    final = np.where(queried & (u.answer(p_post) < 0.0), ABSTAIN, first)
    return Decisions(final=final, queried=queried)


def fixed(action: str, n: int) -> Decisions:
    """Always the same action: B1 (CLOSED) or B2 (KG)."""
    return Decisions(final=np.full(n, action), queried=np.full(n, action == KG))


def threshold(score: np.ndarray, tau: float) -> Decisions:
    """Query the KG when score < tau, otherwise answer closed-book (B3 with score = popularity)."""
    queried = np.asarray(score) < tau
    return Decisions(final=np.where(queried, KG, CLOSED), queried=queried)


def oracle(closed_correct: np.ndarray, kg_correct: np.ndarray, u: Utility) -> Decisions:
    """Upper bound: knows which answers are correct and takes the best action for each question."""
    closed_correct = np.asarray(closed_correct, dtype=bool)
    use_kg = ~closed_correct & np.asarray(kg_correct, dtype=bool) & (u.reward - u.query_cost > 0.0)
    final = np.where(closed_correct, CLOSED, np.where(use_kg, KG, ABSTAIN))
    return Decisions(final=final, queried=use_kg)


def per_question_utility(d: Decisions, closed_correct: np.ndarray, kg_correct: np.ndarray,
                         u: Utility) -> np.ndarray:
    correct = np.where(d.final == CLOSED, closed_correct, np.where(d.final == KG, kg_correct, False))
    answered = d.final != ABSTAIN
    gain = np.where(answered, np.where(correct.astype(bool), u.reward, -u.penalty), 0.0)
    return gain - d.queried.astype(float) * u.query_cost


def evaluate(d: Decisions, closed_correct: np.ndarray, kg_correct: np.ndarray, u: Utility) -> dict:
    """Mean utility, coverage, accuracy on answered questions, error rate and query rate."""
    util = per_question_utility(d, closed_correct, kg_correct, u)
    correct = np.where(d.final == CLOSED, closed_correct, np.where(d.final == KG, kg_correct, False))
    answered = d.final != ABSTAIN
    return {
        "utility": float(util.mean()),
        "coverage": float(answered.mean()),
        "accuracy_answered": float(correct[answered].mean()) if answered.any() else float("nan"),
        "error_rate": float((answered & ~correct.astype(bool)).mean()),
        "query_rate": float(d.queried.mean()),
        "closed_rate": float((d.final == CLOSED).mean()),
        "abstain_rate": float((d.final == ABSTAIN).mean()),
    }


def fit_threshold(score: np.ndarray, closed_correct: np.ndarray, kg_correct: np.ndarray,
                  u: Utility) -> float:
    """Threshold on score that maximises mean utility (ties broken by the smallest threshold)."""
    candidates = np.unique(np.concatenate([[-np.inf], np.asarray(score, dtype=float), [np.inf]]))
    utils = [per_question_utility(threshold(score, t), closed_correct, kg_correct, u).mean()
             for t in candidates]
    return float(candidates[int(np.argmax(utils))])


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0,
                        level: float = 0.95) -> tuple[float, float]:
    """CI for mean(a - b) when a and b are per-question utilities on the same questions."""
    return bootstrap_ci(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), n_boot, seed, level)
