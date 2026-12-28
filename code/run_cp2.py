"""Checkpoint 2: realistic entity linking, two-stage decision policy and baselines B1-B5.

Reuses the closed-book answers and confidences saved by CP1 (results/cp1/predictions.csv), so the
LLM only extracts (subject, relation) from each question and answers with the facts found through
realistic linking: Wikidata search returns up to 20 candidates, only those with the asked relation
are kept, and the first of them in Wikidata's search order is chosen. The number of candidates was
selected on a separate development set (run_linking_dev.py).

Policies, all scored with the same utility (reward, penalty for a wrong answer, cost per KG query):
  B1      always answer closed-book
  B2      always query the KG (realistic linking) and answer with the facts
  B3      query the KG when entity popularity is below a threshold (Mallen et al., 2023)
  B4      two-stage policy driven by a cheap LR(popularity, relation) instead of LLM confidence
  B5      two-stage policy driven by raw, uncalibrated LLM confidences
  Ours    two-stage policy driven by calibrated confidences
  Oracle  best action for each question (upper bound)

Usage: python run_cp2.py
       python run_cp2.py --rescore
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import linking
import metrics as M
import policy as P
from run_cp1 import POP_BINS, batches

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
CP1_PREDICTIONS = ROOT / "results" / "cp1" / "predictions.csv"
OUT_DIR = ROOT / "results" / "cp2"
LIST_COLUMNS = ("kg_objects", "kg_objects_r", "samples", "candidate_ids", "candidate_ranks")
QUERY_COSTS = np.round(np.linspace(0.0, 0.5, 11), 2)

POLICY_NAMES = {
    "B1": "B1 always closed-book",
    "B2": "B2 always query KG",
    "B3": "B3 popularity threshold",
    "B4": "B4 LR(popularity, relation)",
    "B5": "B5 raw confidence",
    "ours": "Ours (calibrated)",
    "ours_iso": "Ours (isotonic)",
    "oracle": "Oracle (upper bound)",
}


def read_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    df = pd.read_csv(path)
    df["pop_bin"] = pd.Categorical(df.pop_bin, categories=POP_BINS, ordered=True)
    for col in LIST_COLUMNS:
        if col in df:
            df[col] = df[col].map(json.loads)
    for col in ("b1_answer", "b2_answer", "b2r_answer", "extraction"):
        if col in df:
            df[col] = df[col].fillna("").astype(str)
    for col in ("subj_pred", "rel_pred", "linked_qid", "link_method"):
        if col in df:
            df[col] = df[col].astype(object).where(df[col].notna(), None)
    return df


def write_predictions(df: pd.DataFrame, path: Path):
    out = df.copy()
    for col in LIST_COLUMNS:
        if col in out:
            out[col] = out[col].map(lambda v: json.dumps(v, ensure_ascii=False))
    out.to_csv(path, index=False)


def generate(df: pd.DataFrame, model: str, dtype: str, batch: int, n_candidates: int) -> pd.DataFrame:
    """LLM extraction of (subject, relation), realistic linking, and KG-grounded answers."""
    import torch

    from llm import LLM

    llm = LLM(model, dtype=getattr(torch, dtype))
    questions = list(df.question)

    t0 = time.time()
    extracted = []
    for b in batches(questions, batch):
        texts, _, _ = llm.complete(linking.EXTRACT_SYSTEM, [linking.extraction_prompt(q) for q in b])
        extracted.extend(texts)
        print(f"  extraction {len(extracted)}/{len(df)}  ({(time.time() - t0) / len(extracted):.1f}s/question)")
    parsed = [linking.parse_extraction(t) for t in extracted]
    df["extraction"] = extracted
    df["subj_pred"] = [s for s, _ in parsed]
    df["rel_pred"] = [r for _, r in parsed]

    t0 = time.time()
    cands = linking.candidates([s for s, _ in parsed], [r for _, r in parsed], limit=n_candidates)
    df["n_candidates"] = [c["n_hits"] for c in cands]
    df["candidate_ids"] = [[e["id"] for e in c["entries"]] for c in cands]
    df["candidate_ranks"] = [[e["rank"] for e in c["entries"]] for c in cands]
    print(f"Candidates: {time.time() - t0:.0f}s, "
          f"with the relation={np.mean([bool(c['entries']) for c in cands]):.2%}")

    t0 = time.time()
    links = linking.pick_first(cands)
    df["linked_qid"] = [r["linked_qid"] for r in links]
    df["link_method"] = [r["link_method"] for r in links]
    df["kg_objects_r"] = [r["kg_objects"] for r in links]
    print(f"Candidate choice: {time.time() - t0:.0f}s, {df.link_method.value_counts().to_dict()}")

    contexts = ["\n".join(f"{s} -- {r} -- {o}" for o in objs[:10]) or "(no facts found)"
                for (s, r), objs in zip(parsed, df.kg_objects_r)]
    t0 = time.time()
    answers, logp = [], []
    for b in batches(list(zip(questions, contexts)), batch):
        a, lp_mean, _ = llm.greedy([q for q, _ in b], contexts=[c for _, c in b])
        answers.extend(a)
        logp.extend(lp_mean)
        print(f"  KG answers {len(answers)}/{len(df)}  ({(time.time() - t0) / len(answers):.1f}s/question)")
    df["b2r_answer"] = answers
    df["b2r_logp_mean"] = logp
    return df


def oof_proba(X: np.ndarray, y: np.ndarray, folds: StratifiedKFold) -> np.ndarray:
    """Out-of-fold P(y=1) from a standardised logistic regression."""
    y = np.asarray(y, dtype=int)
    if y.min() == y.max():
        return np.full(len(y), float(y.mean()))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]


def oof_isotonic(x: np.ndarray, y: np.ndarray, folds: StratifiedKFold) -> np.ndarray:
    """Out-of-fold isotonic calibration of a scalar score."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    out = np.zeros(len(y))
    for train, test in folds.split(x.reshape(-1, 1), y):
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x[train], y[train])
        out[test] = model.predict(x[test])
    return out


def cv_threshold(score: np.ndarray, closed: np.ndarray, kg: np.ndarray, u: P.Utility,
                 folds: StratifiedKFold) -> P.Decisions:
    """B3: threshold fitted on the training folds, applied to the held-out fold."""
    final = np.empty(len(score), dtype=object)
    queried = np.zeros(len(score), dtype=bool)
    for train, test in folds.split(score.reshape(-1, 1), closed):
        tau = P.fit_threshold(score[train], closed[train], kg[train], u)
        d = P.threshold(score[test], tau)
        final[test] = d.final
        queried[test] = d.queried
    return P.Decisions(final=final.astype(str), queried=queried)


def build_policies(df: pd.DataFrame, u: P.Utility, folds: StratifiedKFold) -> dict[str, P.Decisions]:
    closed = df.b1_correct.to_numpy(bool)
    kg = df.b2r_correct.to_numpy(bool)
    n = len(df)
    return {
        "B1": P.fixed(P.CLOSED, n),
        "B2": P.fixed(P.KG, n),
        "B3": cv_threshold(np.log1p(df.s_pop.to_numpy(float)), closed, kg, u, folds),
        "B4": P.two_stage(df.conf_pop_lr.to_numpy(), df.q_pre.to_numpy(), df.p_post.to_numpy(), u),
        "B5": P.two_stage(df.conf_seqprob.to_numpy(), df.q_pre.to_numpy(),
                          np.exp(df.b2r_logp_mean.to_numpy()), u),
        "ours": P.two_stage(df.conf_platt.to_numpy(), df.q_pre.to_numpy(), df.p_post.to_numpy(), u),
        "ours_iso": P.two_stage(df.conf_isotonic.to_numpy(), df.q_pre.to_numpy(), df.p_post.to_numpy(), u),
        "oracle": P.oracle(closed, kg, u),
    }


def calibration_report(conf: np.ndarray, y: np.ndarray) -> dict:
    return {"AUROC": M.auroc(conf, y), "ECE": M.ece(conf, y), "Brier": M.brier(conf, y)}


def utility_plot(sensitivity: dict, default_cost: float, path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for key, name in POLICY_NAMES.items():
        style = "k--" if key == "oracle" else ("o-" if key == "ours" else ".-")
        ax.plot(QUERY_COSTS, [sensitivity[str(c)][key] for c in QUERY_COSTS], style, label=name,
                lw=2.2 if key == "ours" else 1.2)
    ax.axvline(default_cost, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("cost per KG query (λ)")
    ax.set_ylabel("mean utility per question")
    ax.set_title("Utility of each policy vs. query cost")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def actions_plot(results: dict, path: Path):
    keys = list(POLICY_NAMES)
    parts = {"closed-book": [results[k]["closed_rate"] for k in keys],
             "KG": [results[k]["coverage"] - results[k]["closed_rate"] for k in keys],
             "abstain": [results[k]["abstain_rate"] for k in keys]}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    left = np.zeros(len(keys))
    for label, values in parts.items():
        ax.barh([POLICY_NAMES[k] for k in keys], values, left=left, label=label)
        left += np.asarray(values)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of questions")
    ax.set_title("Final action of each policy")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def accuracy_plot(df: pd.DataFrame, path: Path):
    acc = df.groupby("pop_bin", observed=True)[["b1_correct", "b2_correct", "b2r_correct"]].mean()
    ax = acc.rename(columns={"b1_correct": "B1 closed-book", "b2_correct": "B2 oracle linking",
                             "b2r_correct": "B2 realistic linking"}).plot.bar(figsize=(7.5, 3.6), rot=0)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_ylabel("accuracy")
    ax.set_xlabel("subject popularity quartile")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by entity popularity")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate(df: pd.DataFrame, args: argparse.Namespace, out_dir: Path):
    u = P.Utility(args.reward, args.penalty, args.query_cost)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)

    df["b2r_correct"] = [M.is_correct(a, pa) for a, pa in zip(df.b2r_answer, df.possible_answers)]
    df["kg_found_r"] = df.kg_objects_r.map(bool)
    df["kg_has_gold_r"] = [any(M.is_correct(o, pa) for o in objs)
                           for objs, pa in zip(df.kg_objects_r, df.possible_answers)]
    df["rel_correct"] = df.rel_pred == df.prop
    df["subj_correct"] = [isinstance(s, str) and isinstance(g, str) and M.normalize(s) == M.normalize(g)
                          for s, g in zip(df.subj_pred, df.subj)]
    df["link_correct"] = df.linked_qid == df.qid
    df["gold_in_candidates"] = [q in ids for q, ids in zip(df.qid, df.candidate_ids)]
    first_top5 = [next((i for i, r in zip(ids, ranks) if r < 5), None)
                  for ids, ranks in zip(df.candidate_ids, df.candidate_ranks)]
    first_all = [ids[0] if ids else None for ids in df.candidate_ids]
    needs_choice = df.candidate_ids.map(len) > 1
    df["agree"] = [M.agrees(a, objs) for a, objs in zip(df.b1_answer, df.kg_objects_r)]
    kg = df.b2r_correct.to_numpy(bool)
    closed = df.b1_correct.to_numpy(bool)
    df["conf_isotonic"] = oof_isotonic(df.logp_mean.to_numpy(), closed, folds)

    rel_dummies = pd.get_dummies(df.rel_pred.fillna("none"), prefix="rel")
    X_pre = rel_dummies.assign(logpop=np.log1p(df.s_pop)).to_numpy(float)
    df["q_pre"] = oof_proba(X_pre, kg, folds)
    X_post = df[["kg_found_r", "agree", "b2r_logp_mean"]].to_numpy(float)
    df["p_post"] = oof_proba(X_post, kg, folds)

    decisions = build_policies(df, u, folds)
    results = {}
    for key, d in decisions.items():
        res = P.evaluate(d, closed, kg, u)
        res["utility_ci95"] = P.bootstrap_ci(P.per_question_utility(d, closed, kg, u), seed=args.seed)
        results[key] = res
        df[f"action_{key}"] = d.final

    util = {k: P.per_question_utility(d, closed, kg, u) for k, d in decisions.items()}
    paired = {f"ours - {POLICY_NAMES[k]}": P.paired_bootstrap_ci(util["ours"], util[k], seed=args.seed)
              for k in ("B2", "B3", "B4", "B5", "ours_iso")}

    sensitivity = {}
    for cost in QUERY_COSTS:
        uc = P.Utility(args.reward, args.penalty, float(cost))
        sensitivity[str(cost)] = {k: P.evaluate(d, closed, kg, uc)["utility"]
                                  for k, d in build_policies(df, uc, folds).items()}

    by = ["b1_correct", "b2_correct", "b2r_correct", "link_correct"]
    summary = {
        "n": len(df), "model": args.model, "dtype": args.dtype,
        "candidates": args.candidates,
        "utility": {"reward": u.reward, "penalty": u.penalty, "query_cost": u.query_cost},
        "linking": {
            "relation_accuracy": df.rel_correct.mean(),
            "subject_exact_match": df.subj_correct.mean(),
            "search_hits_per_question": df.n_candidates.mean(),
            "candidates_with_relation_per_question": df.candidate_ids.map(len).mean(),
            "gold_among_candidates": df.gold_in_candidates.mean(),
            "entity_accuracy_first_top5 (CP2 v1)": float(np.mean(np.array(first_top5, dtype=object) == df.qid)),
            "entity_accuracy_first_top20": float(np.mean(np.array(first_all, dtype=object) == df.qid)),
            "entity_accuracy": df.link_correct.mean(),
            "share_needing_choice": needs_choice.mean(),
            "choice_accuracy_when_gold_available": df[needs_choice & df.gold_in_candidates].link_correct.mean(),
            "link_method": df.link_method.value_counts(normalize=True).to_dict(),
            "facts_found": df.kg_found_r.mean(),
            "gold_in_facts": df.kg_has_gold_r.mean(),
        },
        "accuracy": {"B1_closed_book": df.b1_correct.mean(), "B2_oracle_linking": df.b2_correct.mean(),
                     "B2_realistic_linking": df.b2r_correct.mean()},
        "accuracy_by_popularity": df.groupby("pop_bin", observed=True)[by].mean().to_dict(),
        "accuracy_by_relation": df.groupby("prop")[by].mean().to_dict(),
        "closed_book_confidence": {
            "seq_prob_raw": calibration_report(df.conf_seqprob, closed),
            "platt": calibration_report(df.conf_platt, closed),
            "isotonic": calibration_report(df.conf_isotonic, closed),
            "LR_popularity_relation": calibration_report(df.conf_pop_lr, closed),
        },
        "kg_answer_confidence": {
            "pre_query_LR": calibration_report(df.q_pre, kg),
            "post_query_LR": calibration_report(df.p_post, kg),
            "post_query_raw_seqprob": calibration_report(np.exp(df.b2r_logp_mean), kg),
        },
        "policies": {POLICY_NAMES[k]: v for k, v in results.items()},
        "paired_utility_difference_ci95": paired,
        "utility_vs_query_cost": {c: {POLICY_NAMES[k]: v for k, v in row.items()}
                                  for c, row in sensitivity.items()},
    }
    summary = json.loads(json.dumps(summary, default=float))

    write_predictions(df, out_dir / "predictions_cp2.csv")
    (out_dir / "summary_cp2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    utility_plot(sensitivity, u.query_cost, out_dir / "utility_vs_query_cost.png")
    actions_plot(results, out_dir / "policy_actions.png")
    accuracy_plot(df, out_dir / "accuracy_by_popularity_cp2.png")
    print(f"Results saved to {out_dir / 'summary_cp2.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=20, help="Wikidata search hits per question")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", type=float, default=1.0, help="utility of a correct answer")
    ap.add_argument("--penalty", type=float, default=1.0, help="loss of a wrong answer")
    ap.add_argument("--query-cost", type=float, default=0.1, help="cost of one KG query")
    ap.add_argument("--rescore", action="store_true",
                    help="re-evaluate results/cp2/predictions_cp2.csv without running the LLM")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.rescore:
        df = read_predictions(OUT_DIR / "predictions_cp2.csv")
        summary_path = OUT_DIR / "summary_cp2.json"
        if summary_path.exists():
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            args.model = previous.get("model", args.model)
            args.dtype = previous.get("dtype", args.dtype)
            args.candidates = previous.get("candidates", args.candidates)
    else:
        df = read_predictions(CP1_PREDICTIONS)
        print(f"{len(df)} questions from CP1, model={args.model} ({args.dtype})")
        df = generate(df, args.model, args.dtype, args.batch, args.candidates)
        write_predictions(df, OUT_DIR / "predictions_cp2.csv")
    evaluate(df, args, OUT_DIR)


if __name__ == "__main__":
    main()
