import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import metrics as M
from run_cp1 import batches

ROOT = Path(__file__).parent
PREDICTIONS = ROOT / "results" / "cp2" / "predictions_cp2.csv"
OUT_DIR = ROOT / "results" / "signals"

VERBAL_SYSTEM = ("You will be given a question and a proposed answer. Estimate the probability that the "
                 "proposed answer is correct. Reply with only an integer from 0 to 100.")
NLI_MODEL = "microsoft/deberta-large-mnli"


def verbal_prompt(question: str, answer: str) -> str:
    return f"Question: {question}\nProposed answer: {answer}\nProbability that the answer is correct (0-100):"


def parse_percentage(text: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match is None:
        return float("nan")
    return float(min(max(float(match.group()), 0.0), 100.0)) / 100.0


def verbalised_confidence(df: pd.DataFrame, model: str, dtype: str, batch: int,
                          cache_path: Path) -> dict[str, dict]:
    import torch

    from llm import LLM

    cache: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [r for r in df.itertuples() if str(r.id) not in cache]
    if not todo:
        return cache
    llm = LLM(model, dtype=getattr(torch, dtype))
    t0 = time.time()
    done = 0
    for b in batches(todo, batch):
        texts, _, _ = llm.complete(VERBAL_SYSTEM, [verbal_prompt(r.question, r.b1_answer) for r in b],
                                   max_new_tokens=6)
        for r, text in zip(b, texts):
            cache[str(r.id)] = {"text": text, "conf": parse_percentage(text)}
        done += len(b)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  verbalised {done}/{len(todo)}  ({(time.time() - t0) / done:.2f}s/question)", flush=True)
    return cache


class EntailmentClusterer:
    def __init__(self, name: str = NLI_MODEL, batch: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError(f"{name} has no entailment label: {self.model.config.id2label}")
        self.entail = labels["entailment"]
        self.batch = batch
        self.memo: dict[tuple[str, str], bool] = {}

    def _entails(self, pairs: list[tuple[str, str]]) -> None:
        todo = [p for p in dict.fromkeys(pairs) if p not in self.memo]
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk], return_tensors="pt",
                           padding=True, truncation=True, max_length=128)
            with self.torch.no_grad():
                pred = self.model(**enc).logits.argmax(-1).tolist()
            for p, label in zip(chunk, pred):
                self.memo[p] = label == self.entail

    def cluster(self, question: str, answers: list[str]) -> list[int]:
        texts = [f"{question} {a}" for a in answers]
        keys = [M.normalize(a) for a in answers]
        reps: list[int] = []
        ids = [-1] * len(answers)
        for i, key in enumerate(keys):
            same = next((c for c, r in enumerate(reps) if keys[r] == key), None)
            if same is None:
                pairs = [p for r in reps for p in ((texts[i], texts[r]), (texts[r], texts[i]))]
                self._entails(pairs)
                same = next((c for c, r in enumerate(reps)
                             if self.memo[(texts[i], texts[r])] and self.memo[(texts[r], texts[i])]), None)
            if same is None:
                reps.append(i)
                same = len(reps) - 1
            ids[i] = same
        return ids


def semantic_signals(df: pd.DataFrame, cache_path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [r for r in df.itertuples() if str(r.id) not in cache]
    if not todo:
        return cache
    clusterer = EntailmentClusterer()
    t0 = time.time()
    for n, r in enumerate(todo, 1):
        samples = json.loads(r.samples) if isinstance(r.samples, str) else list(r.samples)
        ids = clusterer.cluster(r.question, [r.b1_answer] + samples)
        greedy_id, sample_ids = ids[0], ids[1:]
        counts = np.bincount(sample_ids)
        probs = counts[counts > 0] / len(sample_ids)
        cache[str(r.id)] = {
            "semantic_entropy": float(-sum(p * math.log(p) for p in probs)),
            "n_clusters": int((counts > 0).sum()),
            "semantic_consistency": float(np.mean([s == greedy_id for s in sample_ids])),
        }
        if n % 50 == 0 or n == len(todo):
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  semantic {n}/{len(todo)}  ({(time.time() - t0) / n:.2f}s/question)", flush=True)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--only", choices=["verbal", "semantic"], default=None)
    args = ap.parse_args()

    if not PREDICTIONS.exists():
        raise FileNotFoundError(f"{PREDICTIONS} not found; run run_cp2.py first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PREDICTIONS)
    df["b1_answer"] = df.b1_answer.fillna("").astype(str)

    verbal_path = OUT_DIR / "verbal_cache.json"
    semantic_path = OUT_DIR / "semantic_cache.json"
    if args.only in (None, "verbal"):
        verbalised_confidence(df, args.model, args.dtype, args.batch, verbal_path)
    if args.only in (None, "semantic"):
        semantic_signals(df, semantic_path)
    if not (verbal_path.exists() and semantic_path.exists()):
        return

    verbal = json.loads(verbal_path.read_text(encoding="utf-8"))
    semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
    missing = [i for i in df.id.astype(str) if i not in verbal or i not in semantic]
    if missing:
        raise RuntimeError(f"{len(missing)} questions without signals, run again to finish")
    out = pd.DataFrame({
        "id": df.id,
        "verbal_text": [verbal[str(i)]["text"] for i in df.id],
        "conf_verbal": [verbal[str(i)]["conf"] for i in df.id],
        "semantic_entropy": [semantic[str(i)]["semantic_entropy"] for i in df.id],
        "n_semantic_clusters": [semantic[str(i)]["n_clusters"] for i in df.id],
        "conf_semcons": [semantic[str(i)]["semantic_consistency"] for i in df.id],
    })
    out.to_csv(OUT_DIR / "signals.csv", index=False)
    print(f"Signals saved to {OUT_DIR / 'signals.csv'} "
          f"(verbalised parsed for {out.conf_verbal.notna().mean():.1%})")


if __name__ == "__main__":
    main()
