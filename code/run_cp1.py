"""Checkpoint 1: PopQA + Wikidata pipeline, baselines B1/B2 and first uncertainty signals.

B1 = always answer closed-book; B2 = always query the KG (oracle entity/relation linking,
reported as a diagnostic) and answer with the KG facts as context.

Usage: python run_cp1.py --n 200 --k 5
       python run_cp1.py --n 1000 --k 5 --exclude-dev
       python run_cp1.py --rescore
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

import kg
import metrics as M

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
POP_BINS = ["Q1 (rare)", "Q2", "Q3", "Q4 (popular)"]


def stratified_sample(df: pd.DataFrame, n: int, seed: int, exclude_ids: set | None = None) -> pd.DataFrame:
    """Equal number of questions from each subject-popularity quartile.

    Quartiles are computed on the whole input; questions whose id is in exclude_ids are then left out.
    """
    df = df.copy()
    df["pop_bin"] = pd.qcut(np.log1p(df.s_pop), 4, labels=POP_BINS)
    if exclude_ids:
        df = df[~df.id.isin(exclude_ids)]
    return (df.groupby("pop_bin", observed=True)
              .sample(n // 4, random_state=seed)
              .reset_index(drop=True))


def batches(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def reliability_plot(signals: dict, y, path: Path, n_bins=10):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for name, conf in signals.items():
        conf = np.asarray(conf)
        bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
        xs = [conf[bins == b].mean() for b in range(n_bins) if (bins == b).sum() >= 3]
        ys = [y[bins == b].mean() for b in range(n_bins) if (bins == b).sum() >= 3]
        ax.plot(xs, ys, "o-", label=f"{name} (ECE={M.ece(conf, y):.3f})")
    ax.set_xlabel("confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Reliability diagram (closed-book)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def accuracy_plot(df: pd.DataFrame, path: Path):
    acc = df.groupby("pop_bin", observed=True)[["b1_correct", "b2_correct"]].mean()
    ax = acc.rename(columns={"b1_correct": "B1 closed-book", "b2_correct": "B2 always KG"}).plot.bar(
        figsize=(5.5, 3.5), rot=0)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("subject popularity quartile")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by entity popularity")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of questions (multiple of 4)")
    ap.add_argument("--k", type=int, default=5, help="samples per question for self-consistency")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-dev", action="store_true",
                    help="leave out the development questions in results/dev/dev_questions.csv")
    ap.add_argument("--rescore", action="store_true",
                    help="recompute correctness and metrics from results/cp1/predictions.csv")
    args = ap.parse_args()

    out_dir = ROOT / "results" / "cp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.rescore:
        rescore(out_dir)
        return

    import torch

    from llm import LLM

    exclude = None
    if args.exclude_dev:
        dev_path = ROOT / "results" / "dev" / "dev_questions.csv"
        if not dev_path.exists():
            raise FileNotFoundError(f"{dev_path} not found; run run_linking_dev.py first")
        exclude = set(pd.read_csv(dev_path).id)
    df = stratified_sample(pd.read_csv(ROOT / "data" / "popqa.tsv", sep="\t"), args.n, args.seed, exclude)
    df["qid"] = df.s_uri.map(kg.qid)
    df["pid"] = df.prop.map(kg.RELATION_TO_PID)
    print(f"{len(df)} questions, model={args.model}")

    # --- KG: oracle linking (PopQA gives the Wikidata subject and relation) ---
    t0 = time.time()
    facts = kg.lookup(list(zip(df.qid, df.prop)))
    df["kg_objects"] = [facts[f"{q}|{p}"] for q, p in zip(df.qid, df.pid)]
    df["kg_found"] = df.kg_objects.map(bool)
    df["kg_has_gold"] = [any(M.is_correct(o, pa) for o in objs)
                         for objs, pa in zip(df.kg_objects, df.possible_answers)]
    print(f"KG lookup: {time.time() - t0:.0f}s, coverage={df.kg_found.mean():.2%}")

    # --- LLM ---
    llm = LLM(args.model, dtype=getattr(torch, args.dtype))
    rows = []
    t0 = time.time()
    for i, b in enumerate(batches(df.to_dict("records"), args.batch)):
        qs = [r["question"] for r in b]
        a0, lp_mean, lp_sum = llm.greedy(qs)
        samples = llm.sample(qs, k=args.k)
        ctx = ["\n".join(f"{r['subj']} -- {r['prop']} -- {o}" for o in r["kg_objects"][:10])
               or "(no facts found)" for r in b]
        a1, _, _ = llm.greedy(qs, contexts=ctx)
        for j in range(len(b)):
            rows.append(dict(b1_answer=a0[j], logp_mean=lp_mean[j], logp_sum=lp_sum[j],
                             samples=json.dumps(samples[j], ensure_ascii=False), b2_answer=a1[j]))
        done = (i + 1) * args.batch
        print(f"  {min(done, len(df))}/{len(df)}  ({(time.time() - t0) / min(done, len(df)):.1f}s/question)")
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    evaluate(df, args.model, args.k, out_dir)


def rescore(out_dir: Path):
    """Re-evaluate saved predictions without running the LLM again."""
    pred_path = out_dir / "predictions.csv"
    summary_path = out_dir / "summary.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} not found; run the full pipeline first")
    old = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    df = pd.read_csv(pred_path)
    df["pop_bin"] = pd.Categorical(df.pop_bin, categories=POP_BINS, ordered=True)
    df["kg_objects"] = df.kg_objects.map(json.loads)
    for col in ("b1_answer", "b2_answer"):
        df[col] = df[col].fillna("").astype(str)
    df["kg_has_gold"] = [any(M.is_correct(o, pa) for o in objs)
                         for objs, pa in zip(df.kg_objects, df.possible_answers)]
    evaluate(df, old.get("model", "unknown"), old.get("k_samples", 0), out_dir)


def evaluate(df: pd.DataFrame, model: str, k: int, out_dir: Path):
    """Correctness, uncertainty signals, calibration, summary and plots."""
    # --- correctness and uncertainty signals ---
    df["b1_correct"] = [M.is_correct(a, pa) for a, pa in zip(df.b1_answer, df.possible_answers)]
    df["b2_correct"] = [M.is_correct(a, pa) for a, pa in zip(df.b2_answer, df.possible_answers)]
    smp = df.samples.map(json.loads)
    df["conf_seqprob"] = np.exp(df.logp_mean)                        # geometric-mean token prob
    df["conf_selfcons"] = [M.agreement(s, a) for s, a in zip(smp, df.b1_answer)]
    df["answer_entropy"] = smp.map(M.answer_entropy)
    y = df.b1_correct.astype(int).to_numpy()

    # preview of calibration: Platt scaling on the log-prob, out-of-fold (5-fold CV)
    X = df[["logp_mean"]].to_numpy()
    df["conf_platt"] = cross_val_predict(LogisticRegression(), X, y, cv=5, method="predict_proba")[:, 1]
    # cheap probabilistic baseline preview (B4): popularity + relation only
    Xp = pd.get_dummies(df[["prop"]]).assign(logpop=np.log1p(df.s_pop)).to_numpy(float)
    df["conf_pop_lr"] = cross_val_predict(LogisticRegression(max_iter=1000), Xp, y, cv=5,
                                          method="predict_proba")[:, 1]

    signals = {"seq. prob": df.conf_seqprob, "self-consistency": df.conf_selfcons,
               "Platt(log-prob)": df.conf_platt, "LR(popularity, relation)": df.conf_pop_lr}
    summary = {
        "n": len(df), "model": model, "k_samples": k,
        "accuracy": {"B1_closed_book": df.b1_correct.mean(), "B2_always_KG": df.b2_correct.mean()},
        "kg": {"coverage": df.kg_found.mean(), "gold_in_kg": df.kg_has_gold.mean()},
        "accuracy_by_popularity": df.groupby("pop_bin", observed=True)[["b1_correct", "b2_correct"]]
                                    .mean().to_dict(),
        "uncertainty_closed_book": {
            name: {"AUROC": M.auroc(c, y), "ECE": M.ece(c, y), "Brier": M.brier(c, y)}
            for name, c in signals.items()},
        "AUROC_neg_answer_entropy": M.auroc(-df.answer_entropy, y),
        "AUROC_log_popularity": M.auroc(np.log1p(df.s_pop), y),
    }
    summary = json.loads(json.dumps(summary, default=float))

    df.drop(columns=["kg_objects"]).assign(kg_objects=df.kg_objects.map(json.dumps)) \
      .to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    reliability_plot(signals, y, out_dir / "reliability.png")
    accuracy_plot(df, out_dir / "accuracy_by_popularity.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
