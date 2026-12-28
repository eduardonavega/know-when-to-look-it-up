"""Choose the entity-linking variant on a development set, without looking at the test questions.

The development set is a stratified sample of PopQA questions that are not in the CP1/CP2 test
sample. The development questions are sampled once and then kept fixed in
results/dev/dev_questions.csv, so later changes to the test sample do not change them. For each question the LLM extracts (subject, relation); then each linking variant (first
candidate with the asked relation among the top 5 or the top N search hits) picks a Wikidata entity,
and we measure how often it is the gold entity (the QID given by PopQA, used only for evaluation).

Usage: python run_linking_dev.py
"""
import argparse
import json

import pandas as pd

import kg
import linking
from run_cp1 import ROOT, batches, stratified_sample

OUT_DIR = ROOT / "results" / "dev"


def accuracy(qids: list[str | None], gold: pd.Series) -> float:
    return float((pd.Series(qids, index=gold.index, dtype=object) == gold).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--candidates", type=int, default=20)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    import torch

    from llm import LLM

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = OUT_DIR / "dev_questions.csv"
    if dev_path.exists():
        dev = pd.read_csv(dev_path)
    else:
        full = pd.read_csv(ROOT / "data" / "popqa.tsv", sep="\t")
        test_ids = set(pd.read_csv(ROOT / "results" / "cp1" / "predictions.csv").id)
        dev = stratified_sample(full[~full.id.isin(test_ids)].reset_index(drop=True), args.n, args.seed)
        dev = dev.reset_index(drop=True)
    dev["qid"] = dev.s_uri.map(kg.qid)

    llm = LLM(args.model, dtype=getattr(torch, args.dtype))
    texts = []
    for b in batches(list(dev.question), args.batch):
        out, _, _ = llm.complete(linking.EXTRACT_SYSTEM, [linking.extraction_prompt(q) for q in b])
        texts.extend(out)
    parsed = [linking.parse_extraction(t) for t in texts]
    dev["subj_pred"] = [s for s, _ in parsed]
    dev["rel_pred"] = [r for _, r in parsed]

    cands = linking.candidates(list(dev.subj_pred), list(dev.rel_pred), limit=args.candidates)
    gold = dev.qid
    results = {
        "n": len(dev), "seed": args.seed, "model": args.model, "dtype": args.dtype,
        "relation_accuracy": float((dev.rel_pred == dev.prop).mean()),
        "gold_among_candidates (ceiling)": float(
            sum(q in [e["id"] for e in c["entries"]] for q, c in zip(gold, cands)) / len(dev)),
        "first with relation, top-5 (CP2 v1)": accuracy(
            [(linking.first_with_relation(c, 5) or {}).get("id") for c in cands], gold),
        "first with relation, top-10": accuracy(
            [(linking.first_with_relation(c, 10) or {}).get("id") for c in cands], gold),
        f"first with relation, top-{args.candidates}": accuracy(
            [(linking.first_with_relation(c) or {}).get("id") for c in cands], gold),
    }
    dev.to_csv(OUT_DIR / "dev_questions.csv", index=False)
    (OUT_DIR / "linking_dev.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
