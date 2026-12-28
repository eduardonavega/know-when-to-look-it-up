import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import StandardScaler

import metrics as M
import policy as P
from run_cp1 import POP_BINS
from run_cp2 import oof_isotonic, oof_proba, read_predictions

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
CP2_PREDICTIONS = ROOT / "results" / "cp2" / "predictions_cp2.csv"
SIGNALS = ROOT / "results" / "signals" / "signals.csv"
OUT_DIR = ROOT / "results" / "analysis"
QUERY_COSTS = np.round(np.linspace(0.0, 0.5, 11), 2)

SIGNAL_GROUPS: dict[str, list[str]] = {
    "log-prob": ["logp_mean"],
    "self-consistency": ["conf_selfcons"],
    "lexical entropy": ["answer_entropy"],
    "semantic entropy": ["semantic_entropy", "conf_semcons"],
    "verbalised": ["conf_verbal"],
    "popularity": ["logpop"],
    "relation": ["rel_*"],
}
POST_FEATURES = ["kg_found_r", "agree", "b2r_logp_mean"]

POLICY_NAMES = {
    "B1": "B1 always closed-book",
    "B2": "B2 always query KG",
    "B3": "B3 popularity threshold",
    "B4": "B4 LR(popularity, relation)",
    "B4_nb": "B4' Naive Bayes",
    "B5": "B5 raw confidence",
    "ours": "Ours: Platt(log-prob)",
    "ours_iso": "Ours: isotonic(log-prob)",
    "ours_full": "Ours: LR(all signals)",
    "ours_temp": "Ours: temperature-scaled",
    "oracle": "Oracle (upper bound)",
}


PLOT_LABELS = {
    "oracle": "Oracle (limite superior)",
    "ours_full": "LR(todos os sinais)",
    "ours": "Platt(log-prob)",
    "B4": "B4 LR(popularidade, relação)",
    "B3": "B3 limiar de popularidade",
    "B2": "B2 consultar sempre",
    "B5": "B5 confiança bruta",
}


def load(signals_path: Path) -> pd.DataFrame:
    df = read_predictions(CP2_PREDICTIONS)
    if not signals_path.exists():
        raise FileNotFoundError(f"{signals_path} not found; run run_signals.py first")
    sig = pd.read_csv(signals_path)
    df = df.merge(sig, on="id", how="left", validate="one_to_one")
    n_missing = int(df.conf_verbal.isna().sum())
    df["verbal_parsed"] = df.conf_verbal.notna()
    df["conf_verbal"] = df.conf_verbal.fillna(df.conf_verbal.median())
    df["logpop"] = np.log1p(df.s_pop.astype(float))
    df.attrs["verbal_unparsed"] = n_missing
    return df


def feature_matrix(df: pd.DataFrame, groups: list[str]) -> np.ndarray:
    cols: list[pd.DataFrame] = []
    for g in groups:
        for c in SIGNAL_GROUPS[g]:
            if c == "rel_*":
                cols.append(pd.get_dummies(df.rel_pred.fillna("none"), prefix="rel").astype(float))
            else:
                cols.append(df[[c]].astype(float))
    return pd.concat(cols, axis=1).to_numpy(float)


def platt(score: np.ndarray, y: np.ndarray, folds: StratifiedKFold) -> np.ndarray:
    return oof_proba(np.asarray(score, dtype=float).reshape(-1, 1), y, folds)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        z = logits / np.exp(log_t)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    return float(np.exp(minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded").x))


def temperature_scaled(X: np.ndarray, y: np.ndarray, folds: StratifiedKFold,
                       seed: int) -> tuple[np.ndarray, np.ndarray, list[float]]:
    raw = np.zeros(len(y))
    scaled = np.zeros(len(y))
    temps: list[float] = []
    for train, test in folds.split(X, y):
        fit_idx, cal_idx = train_test_split(train, test_size=0.25, stratify=y[train], random_state=seed)
        scaler = StandardScaler().fit(X[fit_idx])
        clf = LogisticRegression(C=1e4, max_iter=5000).fit(scaler.transform(X[fit_idx]), y[fit_idx])
        t = fit_temperature(clf.decision_function(scaler.transform(X[cal_idx])), y[cal_idx])
        z = clf.decision_function(scaler.transform(X[test]))
        raw[test] = 1.0 / (1.0 + np.exp(-z))
        scaled[test] = 1.0 / (1.0 + np.exp(-z / t))
        temps.append(t)
    return raw, scaled, temps


def naive_bayes(df: pd.DataFrame, y: np.ndarray, folds: StratifiedKFold) -> np.ndarray:
    feats = pd.DataFrame({
        "rel": df.rel_pred.fillna("none").astype("category").cat.codes,
        "pop": pd.qcut(df.logpop, 5, labels=False, duplicates="drop"),
        "logp": pd.qcut(df.logp_mean, 5, labels=False, duplicates="drop"),
    }).to_numpy(int)
    out = np.zeros(len(y))
    for train, test in folds.split(feats, y):
        model = CategoricalNB(min_categories=feats.max(axis=0) + 1).fit(feats[train], y[train])
        out[test] = model.predict_proba(feats[test])[:, 1]
    return out


def aurc(conf: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-np.asarray(conf, dtype=float), kind="stable")
    errors = 1.0 - np.asarray(y, dtype=float)[order]
    return float(np.mean(np.cumsum(errors) / np.arange(1, len(errors) + 1)))


def accuracy_at_coverage(conf: np.ndarray, y: np.ndarray, coverage: float) -> float:
    k = max(1, int(round(coverage * len(y))))
    order = np.argsort(-np.asarray(conf, dtype=float), kind="stable")
    return float(np.asarray(y, dtype=float)[order[:k]].mean())


def signal_report(conf: np.ndarray, y: np.ndarray, probability: bool) -> dict:
    out = {"AUROC": M.auroc(conf, y), "AURC": aurc(conf, y),
           "acc@10%": accuracy_at_coverage(conf, y, 0.10), "acc@20%": accuracy_at_coverage(conf, y, 0.20)}
    if probability:
        out.update({"ECE": M.ece(conf, y), "Brier": M.brier(conf, y)})
    return out


def risk_coverage(conf: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(conf, dtype=float), kind="stable")
    correct = np.asarray(y, dtype=float)[order]
    k = np.arange(1, len(correct) + 1)
    return k / len(correct), 1.0 - np.cumsum(correct) / k


def policy_results(decisions: dict[str, P.Decisions], closed: np.ndarray, kg: np.ndarray, u: P.Utility,
                   seed: int) -> dict:
    out = {}
    for key, d in decisions.items():
        res = P.evaluate(d, closed, kg, u)
        res["utility_ci95"] = P.bootstrap_ci(P.per_question_utility(d, closed, kg, u), seed=seed)
        out[key] = res
    return out


def build_policies(df: pd.DataFrame, u: P.Utility, conf: dict[str, np.ndarray],
                   b3: P.Decisions) -> dict[str, P.Decisions]:
    closed = df.b1_correct.to_numpy(bool)
    kg = df.b2r_correct.to_numpy(bool)
    q_pre, p_post = df.q_pre.to_numpy(), df.p_post.to_numpy()
    n = len(df)
    return {
        "B1": P.fixed(P.CLOSED, n),
        "B2": P.fixed(P.KG, n),
        "B3": b3,
        "B4": P.two_stage(conf["lr_pop_rel"], q_pre, p_post, u),
        "B4_nb": P.two_stage(conf["naive_bayes"], q_pre, p_post, u),
        "B5": P.two_stage(df.conf_seqprob.to_numpy(), q_pre, np.exp(df.b2r_logp_mean.to_numpy()), u),
        "ours": P.two_stage(conf["platt_logp"], q_pre, p_post, u),
        "ours_iso": P.two_stage(conf["isotonic_logp"], q_pre, p_post, u),
        "ours_full": P.two_stage(conf["lr_all"], q_pre, p_post, u),
        "ours_temp": P.two_stage(conf["temp_all"], q_pre, p_post, u),
        "oracle": P.oracle(closed, kg, u),
    }


def b3_policy(df: pd.DataFrame, u: P.Utility, folds: StratifiedKFold) -> P.Decisions:
    from run_cp2 import cv_threshold

    return cv_threshold(df.logpop.to_numpy(), df.b1_correct.to_numpy(bool), df.b2r_correct.to_numpy(bool),
                        u, folds)


def error_cause(row: pd.Series) -> str:
    if row.rel_pred != row.prop:
        return "relation extraction"
    if not row.candidate_ids:
        return "no candidate with the relation"
    if row.linked_qid != row.qid:
        return "entity linking" if row.gold_in_candidates else "gold entity not retrieved"
    if not row.kg_found_r:
        return "missing fact"
    if not row.kg_has_gold_r:
        return "KG value differs from gold"
    return "LLM misread the facts"


def reliability_figure(curves: dict[str, np.ndarray], y: np.ndarray, path: Path, n_bins: int = 10):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    edges = np.linspace(0, 1, n_bins + 1)
    for name, conf in curves.items():
        idx = np.minimum(np.digitize(conf, edges) - 1, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() >= 5:
                xs.append(conf[m].mean())
                ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=name)
    ax.set_xlabel("P(correta) prevista")
    ax.set_ylabel("accuracy observada")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def risk_coverage_figure(curves: dict[str, np.ndarray], y: np.ndarray, path: Path):
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    for name, conf in curves.items():
        cov, risk = risk_coverage(conf, y)
        ax.plot(cov, risk, lw=1.2, label=name)
    ax.axhline(1 - y.mean(), color="grey", lw=0.8, ls=":")
    ax.set_xlabel("coverage (respostas closed-book mantidas)")
    ax.set_ylabel("risk (taxa de erro)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def utility_figure(sensitivity: dict[str, dict[str, float]], default_cost: float, path: Path):
    keys = ["oracle", "ours_full", "ours", "B4", "B3", "B2", "B5"]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    for key in keys:
        style = "k--" if key == "oracle" else ("o-" if key.startswith("ours") else ".-")
        ax.plot(QUERY_COSTS, [sensitivity[str(c)][key] for c in QUERY_COSTS], style, ms=3,
                lw=1.6 if key.startswith("ours") else 1.0, label=PLOT_LABELS[key])
    ax.axvline(default_cost, color="grey", lw=0.8, ls=":")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel(r"custo por consulta ao KG $c_q$")
    ax.set_ylabel("utilidade média por pergunta")
    ax.set_ylim(-0.35, 0.7)
    ax.legend(fontsize=6, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def popularity_figure(df: pd.DataFrame, path: Path):
    acc = df.groupby("pop_bin", observed=True)[["b1_correct", "b2_correct", "b2r_correct"]].mean()
    acc = acc.rename(columns={"b1_correct": "closed-book", "b2_correct": "KG, oracle linking",
                              "b2r_correct": "KG, realistic linking"})
    ax = acc.plot.bar(figsize=(3.4, 2.5), rot=0, width=0.8)
    ax.set_xticklabels(["Q1 raro", "Q2", "Q3", "Q4 popular"], fontsize=7)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18), frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def budget_policy(priority: np.ndarray, budget: float, p0: np.ndarray | None, p_post: np.ndarray,
                  u: P.Utility) -> P.Decisions:
    n = len(priority)
    k = int(round(budget * n))
    queried = np.zeros(n, dtype=bool)
    queried[np.argsort(-np.asarray(priority, dtype=float), kind="stable")[:k]] = True
    if p0 is None:
        not_queried = np.full(n, P.ABSTAIN, dtype=object)
    else:
        not_queried = np.where(u.answer(p0) >= 0.0, P.CLOSED, P.ABSTAIN)
    after = np.where(u.answer(p_post) >= 0.0, P.KG, P.ABSTAIN)
    final = np.where(queried, after, not_queried).astype(str)
    return P.Decisions(final=final, queried=queried)


def query_gain(p0: np.ndarray, q: np.ndarray, u: P.Utility) -> np.ndarray:
    return np.maximum(u.answer(q), 0.0) - u.query_cost - np.maximum(u.answer(p0), 0.0)


def matched_budgets(df: pd.DataFrame, conf: dict[str, np.ndarray], u: P.Utility, seed: int,
                    budgets: tuple[float, ...] = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)) -> dict:
    closed = df.b1_correct.to_numpy(bool)
    kg = df.b2r_correct.to_numpy(bool)
    q, p_post = df.q_pre.to_numpy(), df.p_post.to_numpy()
    rng = np.random.default_rng(seed)
    rankers = {
        "random": (rng.random(len(df)), None),
        "low popularity first": (-df.logpop.to_numpy(), None),
        "q only (no closed-book confidence)": (q, None),
        "B4 LR(popularity, relation)": (query_gain(conf["lr_pop_rel"], q, u), conf["lr_pop_rel"]),
        "Ours: Platt(log-prob)": (query_gain(conf["platt_logp"], q, u), conf["platt_logp"]),
        "Ours: LR(all signals)": (query_gain(conf["lr_all"], q, u), conf["lr_all"]),
    }
    out: dict[str, dict] = {}
    for name, (priority, p0) in rankers.items():
        out[name] = {}
        for b in budgets:
            ev = P.evaluate(budget_policy(priority, b, p0, p_post, u), closed, kg, u)
            out[name][str(b)] = {"utility": ev["utility"], "coverage": ev["coverage"],
                                 "accuracy_answered": ev["accuracy_answered"]}
    return out


def fit_lr(X: np.ndarray, y: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(X)
    return scaler, LogisticRegression(max_iter=2000).fit(scaler.transform(X), y)


def predict_lr(model: tuple[StandardScaler, LogisticRegression], X: np.ndarray) -> np.ndarray:
    scaler, clf = model
    return clf.predict_proba(scaler.transform(X))[:, 1]


def split_half(df: pd.DataFrame, u: P.Utility, n_repeats: int = 10, seed: int = 0) -> dict:
    closed = df.b1_correct.to_numpy(bool)
    kg = df.b2r_correct.to_numpy(bool)
    y = closed.astype(int)
    X_logp = df[["logp_mean"]].to_numpy(float)
    X_all = feature_matrix(df, list(SIGNAL_GROUPS))
    X_cheap = feature_matrix(df, ["popularity", "relation"])
    X_post = df[POST_FEATURES].to_numpy(float)
    logpop = df.logpop.to_numpy()
    n = len(df)
    keys = ("B2", "B3", "B4", "B5", "ours", "ours_full", "oracle")
    utilities: dict[str, list[float]] = {k: [] for k in keys}
    for i in range(n_repeats):
        half_a, half_b = train_test_split(np.arange(n), test_size=0.5, stratify=y, random_state=seed + i)
        p_platt, p_all, p_cheap, q, p_post = (np.zeros(n) for _ in range(5))
        b3_final = np.empty(n, dtype=object)
        b3_queried = np.zeros(n, dtype=bool)
        for fit_idx, ev_idx in ((half_a, half_b), (half_b, half_a)):
            q[ev_idx] = predict_lr(fit_lr(X_cheap[fit_idx], kg[fit_idx]), X_cheap[ev_idx])
            p_post[ev_idx] = predict_lr(fit_lr(X_post[fit_idx], kg[fit_idx]), X_post[ev_idx])
            p_platt[ev_idx] = predict_lr(fit_lr(X_logp[fit_idx], y[fit_idx]), X_logp[ev_idx])
            p_all[ev_idx] = predict_lr(fit_lr(X_all[fit_idx], y[fit_idx]), X_all[ev_idx])
            p_cheap[ev_idx] = predict_lr(fit_lr(X_cheap[fit_idx], y[fit_idx]), X_cheap[ev_idx])
            d3 = P.threshold(logpop[ev_idx], P.fit_threshold(logpop[fit_idx], closed[fit_idx], kg[fit_idx], u))
            b3_final[ev_idx] = d3.final
            b3_queried[ev_idx] = d3.queried
        decisions = {
            "B2": P.fixed(P.KG, n),
            "B3": P.Decisions(final=b3_final.astype(str), queried=b3_queried),
            "B4": P.two_stage(p_cheap, q, p_post, u),
            "B5": P.two_stage(df.conf_seqprob.to_numpy(), q, np.exp(df.b2r_logp_mean.to_numpy()), u),
            "ours": P.two_stage(p_platt, q, p_post, u),
            "ours_full": P.two_stage(p_all, q, p_post, u),
            "oracle": P.oracle(closed, kg, u),
        }
        for key, d in decisions.items():
            utilities[key].append(P.evaluate(d, closed, kg, u)["utility"])
    return {POLICY_NAMES[k]: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
            for k, v in utilities.items()}


def audit_table(df: pd.DataFrame) -> pd.DataFrame:
    oracle_errors = df[~df.b2_correct].assign(audit_set="oracle linking, KG answer wrong",
                                               kg_objects_used=lambda d: d.kg_objects)
    linked_errors = df[df.link_correct & ~df.b2r_correct].assign(audit_set="realistic linking, right entity, wrong",
                                                                  kg_objects_used=lambda d: d.kg_objects_r)
    cols = ["audit_set", "id", "question", "prop", "possible_answers", "kg_objects_used", "b2_answer", "b2r_answer"]
    return pd.concat([oracle_errors, linked_errors])[cols]


def jensen_check(df: pd.DataFrame, p0: np.ndarray, u: P.Utility, folds: StratifiedKFold, n_bins: int = 10) -> dict:
    closed = df.b1_correct.to_numpy(bool)
    kg = df.b2r_correct.to_numpy(bool)
    q, p_post = df.q_pre.to_numpy(), df.p_post.to_numpy()
    plug_in = P.two_stage(p0, q, p_post, u)
    direct = (plug_in.final == P.ABSTAIN) & ~plug_in.queried
    would_answer = direct & (u.answer(p_post) >= 0.0)

    value_after = np.maximum(u.answer(p_post), 0.0)
    expected = np.zeros(len(df))
    for train, test in folds.split(q.reshape(-1, 1), kg):
        edges = np.unique(np.quantile(q[train], np.linspace(0.0, 1.0, n_bins + 1)))
        train_bin = np.clip(np.searchsorted(edges, q[train], side="right") - 1, 0, len(edges) - 2)
        test_bin = np.clip(np.searchsorted(edges, q[test], side="right") - 1, 0, len(edges) - 2)
        means = pd.Series(value_after[train]).groupby(train_bin).mean()
        expected[test] = pd.Series(test_bin).map(means).fillna(float(value_after[train].mean())).to_numpy()
    eu_answer = u.answer(p0)
    eu_query = expected - u.query_cost
    first = np.where((eu_answer >= eu_query) & (eu_answer >= 0.0), P.CLOSED,
                     np.where(eu_query >= 0.0, P.KG, P.ABSTAIN))
    final = np.where(first == P.KG, np.where(u.answer(p_post) >= 0.0, P.KG, P.ABSTAIN), first).astype(str)
    corrected = P.Decisions(final=final, queried=first == P.KG)
    plug_eval = P.evaluate(plug_in, closed, kg, u)
    corr_eval = P.evaluate(corrected, closed, kg, u)
    gained = int((would_answer & kg).sum())
    lost = int((would_answer & ~kg).sum())
    return {
        "direct_abstentions": int(direct.sum()),
        "kg_right_among_direct": int((direct & kg).sum()),
        "stage2_would_answer": int(would_answer.sum()),
        "would_be_correct": gained,
        "would_be_wrong": lost,
        "utility_change_if_queried": float((gained - lost - u.query_cost * direct.sum()) / len(df)),
        "plug_in": {"utility": plug_eval["utility"], "query_rate": plug_eval["query_rate"]},
        "binned_expectation": {"utility": corr_eval["utility"], "query_rate": corr_eval["query_rate"]},
        "paired_ci95_plug_in_minus_binned": P.paired_bootstrap_ci(
            P.per_question_utility(plug_in, closed, kg, u), P.per_question_utility(corrected, closed, kg, u)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", type=float, default=1.0)
    ap.add_argument("--penalty", type=float, default=1.0)
    ap.add_argument("--query-cost", type=float, default=0.1)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load(SIGNALS)
    u = P.Utility(args.reward, args.penalty, args.query_cost)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    y = df.b1_correct.to_numpy(int)
    closed = y.astype(bool)
    kg = df.b2r_correct.to_numpy(bool)

    all_groups = list(SIGNAL_GROUPS)
    X_all = feature_matrix(df, all_groups)
    temp_raw, temp_scaled, temps = temperature_scaled(X_all, y, folds, args.seed)
    conf = {
        "platt_logp": df.conf_platt.to_numpy(),
        "isotonic_logp": oof_isotonic(df.logp_mean.to_numpy(), y, folds),
        "lr_pop_rel": oof_proba(feature_matrix(df, ["popularity", "relation"]), y, folds),
        "naive_bayes": naive_bayes(df, y, folds),
        "lr_pop_rel_logp": oof_proba(feature_matrix(df, ["popularity", "relation", "log-prob"]), y, folds),
        "lr_all": oof_proba(X_all, y, folds),
        "lr_all_unscaled_C1e4": temp_raw,
        "temp_all": temp_scaled,
    }

    raw_signals = {
        "seq. prob (raw)": (df.conf_seqprob.to_numpy(), True),
        "self-consistency (raw)": (df.conf_selfcons.to_numpy(), True),
        "neg. lexical entropy": (-df.answer_entropy.to_numpy(), False),
        "neg. semantic entropy": (-df.semantic_entropy.to_numpy(), False),
        "semantic consistency (raw)": (df.conf_semcons.to_numpy(), True),
        "verbalised (raw)": (df.conf_verbal.to_numpy(), True),
        "log popularity": (df.logpop.to_numpy(), False),
    }
    signals_table = {name: signal_report(c, y, prob) for name, (c, prob) in raw_signals.items()}
    platt_table = {name.split(" (")[0]: signal_report(platt(c, y, folds), y, True)
                   for name, (c, _) in raw_signals.items()}
    calibrated_table = {name: signal_report(c, y, True) for name, c in conf.items()}

    ablation_pre = {}
    for g in ["none"] + all_groups:
        groups = [x for x in all_groups if x != g]
        p = oof_proba(feature_matrix(df, groups), y, folds)
        d = P.two_stage(p, df.q_pre.to_numpy(), df.p_post.to_numpy(), u)
        ablation_pre[f"without {g}" if g != "none" else "all signals"] = {
            **signal_report(p, y, True), "utility": P.evaluate(d, closed, kg, u)["utility"],
            "closed_rate": P.evaluate(d, closed, kg, u)["closed_rate"]}
    only = {}
    for g in all_groups:
        p = oof_proba(feature_matrix(df, [g]), y, folds)
        d = P.two_stage(p, df.q_pre.to_numpy(), df.p_post.to_numpy(), u)
        only[f"only {g}"] = {**signal_report(p, y, True), "utility": P.evaluate(d, closed, kg, u)["utility"]}

    ablation_post = {}
    for drop in [None] + POST_FEATURES:
        cols = [c for c in POST_FEATURES if c != drop]
        p_post = oof_proba(df[cols].to_numpy(float), kg, folds)
        d = P.two_stage(conf["platt_logp"], df.q_pre.to_numpy(), p_post, u)
        ev = P.evaluate(d, closed, kg, u)
        ablation_post["all post-query features" if drop is None else f"without {drop}"] = {
            "AUROC": M.auroc(p_post, kg), "ECE": M.ece(p_post, kg), "Brier": M.brier(p_post, kg),
            "utility": ev["utility"], "coverage": ev["coverage"], "accuracy_answered": ev["accuracy_answered"]}
    no_second_stage = P.two_stage(conf["platt_logp"], df.q_pre.to_numpy(), np.ones(len(df)), u)
    ablation_post["no post-query abstention"] = P.evaluate(no_second_stage, closed, kg, u)
    always_query_then_decide = P.Decisions(
        final=np.where(u.answer(df.p_post.to_numpy()) < 0, P.ABSTAIN, P.KG), queried=np.ones(len(df), bool))
    ablation_post["B2 + post-query abstention"] = P.evaluate(always_query_then_decide, closed, kg, u)

    b3 = b3_policy(df, u, folds)
    decisions = build_policies(df, u, conf, b3)
    results = policy_results(decisions, closed, kg, u, args.seed)
    util = {k: P.per_question_utility(d, closed, kg, u) for k, d in decisions.items()}
    paired = {f"{a} - {b}": P.paired_bootstrap_ci(util[a], util[b], seed=args.seed)
              for a, b in [("ours", "B2"), ("ours", "B3"), ("ours", "B4"), ("ours", "B5"), ("ours", "B4_nb"),
                           ("ours_full", "ours"), ("ours_full", "B4"), ("ours_full", "B2"),
                           ("ours_temp", "ours_full")]}
    same_action = {f"ours vs {k}": float(np.mean(decisions["ours"].final == decisions[k].final))
                   for k in ("B4", "ours_iso", "ours_full", "B4_nb")}

    sensitivity = {}
    for cost in QUERY_COSTS:
        uc = P.Utility(args.reward, args.penalty, float(cost))
        b3c = b3_policy(df, uc, folds)
        dc = build_policies(df, uc, conf, b3c)
        sensitivity[str(cost)] = {k: P.evaluate(d, closed, kg, uc)["utility"] for k, d in dc.items()}
        sensitivity[str(cost) + "_query_rate"] = {k: P.evaluate(d, closed, kg, uc)["query_rate"]
                                                  for k, d in dc.items()}
    penalties = {}
    for pen in (0.5, 1.0, 2.0):
        up = P.Utility(args.reward, pen, args.query_cost)
        b3p = b3_policy(df, up, folds)
        dp = build_policies(df, up, conf, b3p)
        penalties[str(pen)] = {k: P.evaluate(d, closed, kg, up) for k, d in dp.items()
                               if k in ("B2", "B3", "B4", "ours", "ours_full", "oracle")}

    transfer = {}
    q4 = (df.pop_bin == POP_BINS[-1]).to_numpy()
    q1 = (df.pop_bin == POP_BINS[0]).to_numpy()
    for name, groups in [("Platt(log-prob)", ["log-prob"]), ("LR(popularity, relation)", ["popularity", "relation"]),
                         ("LR(all signals)", all_groups)]:
        X = feature_matrix(df, groups)
        for label, test_mask in [("train Q1-Q3, test Q4", q4), ("train Q2-Q4, test Q1", q1)]:
            model = LogisticRegression(max_iter=2000)
            scaler = StandardScaler().fit(X[~test_mask])
            model.fit(scaler.transform(X[~test_mask]), y[~test_mask])
            p = model.predict_proba(scaler.transform(X[test_mask]))[:, 1]
            in_dist = oof_proba(X, y, folds)[test_mask]
            transfer[f"{name} | {label}"] = {
                "shifted": {"AUROC": M.auroc(p, y[test_mask]), "ECE": M.ece(p, y[test_mask]),
                            "Brier": M.brier(p, y[test_mask]), "mean_p": float(p.mean())},
                "in_distribution_oof": {"AUROC": M.auroc(in_dist, y[test_mask]),
                                        "ECE": M.ece(in_dist, y[test_mask]),
                                        "Brier": M.brier(in_dist, y[test_mask])},
                "base_rate": float(y[test_mask].mean())}

    group_folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    groups = df.subj.fillna("").astype(str).to_numpy()
    p_group = np.zeros(len(df))
    X_logp = df[["logp_mean"]].to_numpy(float)
    for train, test in group_folds.split(X_logp, y, groups):
        model = LogisticRegression().fit(X_logp[train], y[train])
        p_group[test] = model.predict_proba(X_logp[test])[:, 1]
    leakage = {"unique_subjects": int(df.subj.nunique()), "questions": len(df),
               "platt_grouped_by_subject": signal_report(p_group, y, True),
               "ours_utility_grouped": P.evaluate(P.two_stage(p_group, df.q_pre.to_numpy(), df.p_post.to_numpy(), u),
                                                  closed, kg, u)["utility"]}

    budgets = matched_budgets(df, conf, u, args.seed)
    jensen = jensen_check(df, conf["platt_logp"], u, folds)
    disjoint = split_half(df, u, seed=args.seed)
    audit_table(df).to_csv(OUT_DIR / "audit_candidates.csv", index=False)

    df["policy_ours"] = decisions["ours"].final
    df["policy_ours_full"] = decisions["ours_full"].final
    df["conf_lr_all"] = conf["lr_all"]
    df["util_ours"] = util["ours"]
    kg_fail = df[~df.b2r_correct]
    ours_wrong = df[(df.policy_ours == P.KG) & ~df.b2r_correct]
    errors = {
        "B2_realistic_failures": kg_fail.apply(error_cause, axis=1).value_counts().to_dict(),
        "ours_wrong_answers": ours_wrong.apply(error_cause, axis=1).value_counts().to_dict(),
        "ours_abstained_but_kg_right": int(((df.policy_ours == P.ABSTAIN) & df.b2r_correct).sum()),
        "ours_abstained_and_kg_wrong": int(((df.policy_ours == P.ABSTAIN) & ~df.b2r_correct).sum()),
        "confident_closed_book_errors": int(((df.conf_platt > 0.5) & ~df.b1_correct).sum()),
        "verbal_100_share": float((df.conf_verbal >= 0.995).mean()),
        "verbal_100_accuracy": float(df[df.conf_verbal >= 0.995].b1_correct.mean()),
    }
    cols = ["question", "possible_answers", "pop_bin", "prop", "b1_answer", "conf_platt", "conf_lr_all",
            "conf_verbal", "semantic_entropy", "subj_pred", "rel_pred", "linked_qid", "qid", "kg_objects_r",
            "b2r_answer", "q_pre", "p_post", "policy_ours", "policy_ours_full", "b1_correct", "b2r_correct"]
    examples = pd.concat([
        df[(df.policy_ours == P.KG) & df.b2r_correct].sample(8, random_state=args.seed).assign(case="ours KG right"),
        ours_wrong.sample(min(8, len(ours_wrong)), random_state=args.seed).assign(case="ours KG wrong"),
        df[(df.policy_ours == P.ABSTAIN) & df.b2r_correct].sample(6, random_state=args.seed)
          .assign(case="abstained, KG was right"),
        df[(df.conf_verbal >= 0.995) & ~df.b1_correct].sample(6, random_state=args.seed)
          .assign(case="verbalised 100%, wrong"),
        df[df.policy_ours_full == P.CLOSED].head(8).assign(case="ours_full answered closed-book"),
    ])
    examples[["case"] + cols].to_csv(OUT_DIR / "examples.csv", index=False)

    by_rel = df.groupby("prop").agg(
        n=("id", "size"), closed_book=("b1_correct", "mean"), kg_oracle=("b2_correct", "mean"),
        kg_realistic=("b2r_correct", "mean"), relation_extracted=("rel_correct", "mean"),
        entity_linked=("link_correct", "mean"), ours_utility=("util_ours", "mean"),
        ours_full_closed=("policy_ours_full", lambda s: float((s == P.CLOSED).mean()))).round(3)
    by_rel.sort_values("n", ascending=False).to_csv(OUT_DIR / "by_relation.csv")
    by_pop = df.groupby("pop_bin", observed=True).agg(
        closed_book=("b1_correct", "mean"), kg_oracle=("b2_correct", "mean"), kg_realistic=("b2r_correct", "mean"),
        entity_linked=("link_correct", "mean"), ours_utility=("util_ours", "mean")).round(3)

    costs = {
        "llm_calls_per_question": {"closed-book greedy": 1, "self-consistency samples": 5, "verbalised": 1,
                                   "extraction": 1, "KG-grounded answer": 1},
        "nli_calls_total": None,
        "wikidata_requests_per_question": "1 entity search (20 hits) + 1 SPARQL lookup for the candidates",
    }
    sem_cache = ROOT / "results" / "signals" / "semantic_cache.json"
    if sem_cache.exists():
        costs["mean_semantic_clusters"] = float(df.n_semantic_clusters.mean())

    summary = {
        "n": len(df), "verbal_unparsed": df.attrs["verbal_unparsed"],
        "utility": {"reward": u.reward, "penalty": u.penalty, "query_cost": u.query_cost},
        "raw_signals": signals_table, "platt_per_signal": platt_table, "calibrated": calibrated_table,
        "temperatures": temps,
        "ablation_pre_query": ablation_pre, "single_signal_groups": only, "ablation_post_query": ablation_post,
        "policies": {POLICY_NAMES[k]: v for k, v in results.items()},
        "paired_utility_difference_ci95": paired, "same_action_share": same_action,
        "utility_vs_query_cost": sensitivity, "penalty_sensitivity": penalties,
        "popularity_transfer": transfer, "subject_leakage": leakage, "errors": errors,
        "by_popularity": by_pop.to_dict(), "costs": costs,
        "matched_query_budget": budgets, "disjoint_split_half": disjoint, "jensen_lower_bound": jensen,
    }
    summary = json.loads(json.dumps(summary, default=float))
    (OUT_DIR / "summary_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    reliability_figure({"sequence prob. (bruta)": df.conf_seqprob.to_numpy(),
                        "verbalised (bruta)": df.conf_verbal.to_numpy(),
                        "Platt(log-prob)": conf["platt_logp"], "LR(todos os sinais)": conf["lr_all"]},
                       y, OUT_DIR / "reliability.png")
    risk_coverage_figure({"sequence prob.": df.conf_seqprob.to_numpy(),
                          "self-consistency": df.conf_selfcons.to_numpy(),
                          "semantic entropy": -df.semantic_entropy.to_numpy(),
                          "verbalised": df.conf_verbal.to_numpy(),
                          "LR(pop., relação)": conf["lr_pop_rel"], "LR(todos os sinais)": conf["lr_all"]},
                         y, OUT_DIR / "risk_coverage.png")
    utility_figure(sensitivity, u.query_cost, OUT_DIR / "utility_vs_query_cost.png")
    popularity_figure(df, OUT_DIR / "accuracy_by_popularity.png")
    print(f"Results saved to {OUT_DIR / 'summary_analysis.json'}")


if __name__ == "__main__":
    main()
