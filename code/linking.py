"""Realistic entity linking: the LLM extracts (subject, relation), Wikidata search finds candidates,
and the first candidate that has the asked relation is chosen.

Replaces the oracle linking of CP1, where PopQA gave the subject QID and the relation directly.
"""
import kg

RELATIONS = sorted(kg.RELATION_TO_PID, key=len, reverse=True)

EXTRACT_SYSTEM = (
    "Extract the entity that the question is about and the relation that the question asks for. "
    f"The relation must be one of: {', '.join(sorted(kg.RELATION_TO_PID))}. "
    "Reply only in the format: entity | relation"
)

FEW_SHOT = [
    ("Who was the director of Titanic?", "Titanic | director"),
    ("What is Paris the capital of?", "Paris | capital of"),
    ("In what city was Albert Einstein born?", "Albert Einstein | place of birth"),
]

def extraction_prompt(question: str) -> str:
    examples = "\n".join(f"Question: {q}\nAnswer: {a}" for q, a in FEW_SHOT)
    return f"{examples}\nQuestion: {question}\nAnswer:"


def parse_extraction(text: str) -> tuple[str | None, str | None]:
    """Parse 'entity | relation'; the relation is matched against the 16 PopQA relations."""
    head, sep, tail = text.strip().splitlines()[0].partition("|") if text.strip() else ("", "", "")
    subject = head.strip().strip("\"'").strip() or None
    rel_text = " ".join(tail.lower().split()) if sep else ""
    relation = next((r for r in RELATIONS if r == rel_text), None)
    if relation is None:
        relation = next((r for r in RELATIONS if r in rel_text), None)
    return subject, relation


def candidates(subjects: list[str | None], relations: list[str | None], limit: int = 20) -> list[dict]:
    """Search candidates for each question and keep those that have the asked relation in Wikidata.

    Returns one dict per question: the number of search hits and the kept candidates, in search
    order, each with its id, search rank, label, description and KG objects.
    """
    subjects = [s if isinstance(s, str) and s.strip() else None for s in subjects]
    relations = [r if isinstance(r, str) and r in kg.RELATION_TO_PID else None for r in relations]
    names = [s for s, r in zip(subjects, relations) if s and r]
    hits = kg.search(names, limit=limit) if names else {}
    pairs = sorted({(h["id"], r) for s, r in zip(subjects, relations) if s and r for h in hits.get(s, [])})
    facts = kg.lookup(pairs) if pairs else {}

    results = []
    for s, r in zip(subjects, relations):
        if not s or not r:
            results.append({"n_hits": 0, "entries": []})
            continue
        pid = kg.RELATION_TO_PID[r]
        found = hits.get(s, [])
        entries = [{"id": h["id"], "rank": rank, "label": h["label"], "description": h["description"],
                    "objects": facts.get(f"{h['id']}|{pid}", [])}
                   for rank, h in enumerate(found)]
        results.append({"n_hits": len(found), "entries": [e for e in entries if e["objects"]]})
    return results


def first_with_relation(cands: dict, max_rank: int | None = None) -> dict | None:
    """CP2 v1 rule: the first search hit that has the relation (optionally only among the top max_rank)."""
    return next((e for e in cands["entries"] if max_rank is None or e["rank"] < max_rank), None)


def pick_first(cands: list[dict]) -> list[dict]:
    """Default choice: the first candidate with the relation, in Wikidata's search order."""
    picks = [first_with_relation(c) for c in cands]
    return [{"linked_qid": p["id"] if p else None, "link_method": "first" if p else "none",
             "kg_objects": p["objects"] if p else []} for p in picks]
