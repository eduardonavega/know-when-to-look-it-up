"""Wikidata access via SPARQL, with an on-disk cache so each fact is fetched once."""
import json
import time
from pathlib import Path

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

ENDPOINT = "https://query.wikidata.org/sparql"
API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "KLProjectBot/0.1 (https://www.uc.pt; University of Coimbra student project)"
CACHE = Path(__file__).parent / "data" / "kg_cache.json"
SEARCH_CACHE = Path(__file__).parent / "data" / "search_cache.json"

# PopQA relation name -> Wikidata property (subject --P--> object)
RELATION_TO_PID = {
    "occupation": "P106",
    "place of birth": "P19",
    "genre": "P136",
    "father": "P22",
    "mother": "P25",
    "country": "P17",
    "producer": "P162",
    "director": "P57",
    "screenwriter": "P58",
    "composer": "P86",
    "author": "P50",
    "capital of": "P1376",
    "capital": "P36",
    "color": "P462",
    "religion": "P140",
    "sport": "P641",
}


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _load_cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def _query(sparql: SPARQLWrapper, pid: str, qids: list[str]) -> dict[str, list[str]]:
    values = " ".join(f"wd:{q}" for q in qids)
    sparql.setQuery(f"""
        SELECT ?s ?oLabel WHERE {{
          VALUES ?s {{ {values} }}
          ?s wdt:{pid} ?o .
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
        }}""")
    rows = sparql.query().convert()["results"]["bindings"]
    out: dict[str, list[str]] = {q: [] for q in qids}
    for r in rows:
        out[qid(r["s"]["value"])].append(r["oLabel"]["value"])
    return out


def _api_get(params: dict) -> requests.Response:
    """GET wbgetentities, honouring Retry-After when rate-limited."""
    for _ in range(5):
        r = requests.get(API, params={"action": "wbgetentities", "format": "json", **params},
                         headers={"User-Agent": USER_AGENT}, timeout=60)
        if r.status_code != 429:
            r.raise_for_status()
            time.sleep(0.5)
            return r
        time.sleep(int(r.headers.get("retry-after", 10)) + 1)
    r.raise_for_status()


def _query_api(pid: str, qids: list[str]) -> dict[str, list[str]]:
    """Same lookup through the Wikidata Action API (wbgetentities).

    Fallback for when the public SPARQL endpoint is rate-limiting; returns the same triples.
    """
    r = _api_get({"ids": "|".join(qids), "props": "claims"})
    obj_ids: dict[str, list[str]] = {}
    for q in qids:
        claims = r.json()["entities"].get(q, {}).get("claims", {}).get(pid, [])
        obj_ids[q] = [c["mainsnak"]["datavalue"]["value"]["id"] for c in claims
                      if c["mainsnak"].get("snaktype") == "value"]
    all_objs = sorted({o for objs in obj_ids.values() for o in objs})
    labels: dict[str, str] = {}
    for i in range(0, len(all_objs), 50):
        r = _api_get({"ids": "|".join(all_objs[i:i + 50]), "props": "labels", "languages": "en|mul"})
        for o, ent in r.json()["entities"].items():
            lab = ent.get("labels", {})
            labels[o] = (lab.get("en") or lab.get("mul") or {}).get("value", o)
    return {q: [labels.get(o, o) for o in objs] for q, objs in obj_ids.items()}


def lookup(pairs: list[tuple[str, str]], batch_size: int = 50) -> dict[str, list[str]]:
    """Return {"Q123|P57": [object labels]} for (subject QID, relation name) pairs.

    Uses SPARQL; if the endpoint refuses (e.g. rate limit), switches to the Action API.
    An empty list means the KG has no such triple (unknown, not false).
    """
    cache = _load_cache()
    sparql = SPARQLWrapper(ENDPOINT, agent=USER_AGENT)
    sparql.setReturnFormat(JSON)
    use_api = False

    todo: dict[str, list[str]] = {}
    for q, rel in pairs:
        pid = RELATION_TO_PID[rel]
        if f"{q}|{pid}" not in cache:
            todo.setdefault(pid, []).append(q)

    for pid, qids in todo.items():
        qids = sorted(set(qids))
        for i in range(0, len(qids), batch_size):
            chunk = qids[i:i + batch_size]
            if not use_api:
                try:
                    res = _query(sparql, pid, chunk)
                except Exception as e:
                    print(f"SPARQL endpoint unavailable ({e}); using the Wikidata Action API")
                    use_api = True
            if use_api:
                res = _query_api(pid, chunk)
            for q, objs in res.items():
                cache[f"{q}|{pid}"] = objs
            time.sleep(1)  # be polite to the public endpoint
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    return {f"{q}|{RELATION_TO_PID[rel]}": cache[f"{q}|{RELATION_TO_PID[rel]}"] for q, rel in pairs}


def _search_sparql(sparql: SPARQLWrapper, names: list[str], limit: int) -> dict[str, list[dict]]:
    """Wikidata entity search run server-side by the SPARQL service (MWAPI EntitySearch).

    Gives the same ranking as wbsearchentities and works when the Action API is rate-limiting.
    """
    values = " ".join(json.dumps(n, ensure_ascii=False) for n in names)
    sparql.setQuery(f"""
        SELECT ?name ?item ?ordinal ?itemLabel ?itemDescription WHERE {{
          VALUES ?name {{ {values} }}
          SERVICE wikibase:mwapi {{
            bd:serviceParam wikibase:endpoint "www.wikidata.org"; wikibase:api "EntitySearch";
                            mwapi:search ?name; mwapi:language "en"; mwapi:limit "{limit}".
            ?item wikibase:apiOutputItem mwapi:item.
            ?ordinal wikibase:apiOrdinal true.
          }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
        }}""")
    rows = sparql.query().convert()["results"]["bindings"]
    ranked: dict[str, list[tuple[int, dict]]] = {n: [] for n in names}
    for r in rows:
        hit = {"id": qid(r["item"]["value"]), "label": r.get("itemLabel", {}).get("value", ""),
               "description": r.get("itemDescription", {}).get("value", "")}
        ranked[r["name"]["value"]].append((int(r["ordinal"]["value"]), hit))
    return {n: [h for _, h in sorted(hits, key=lambda x: x[0])] for n, hits in ranked.items()}


def search(names: list[str], limit: int = 20, save_every: int = 25, batch: int = 20) -> dict[str, list[dict]]:
    """Return {name: [{"id", "label", "description"}, ...]} from the Wikidata entity search, in Wikidata's ranking order.

    This is the realistic replacement for the QID that PopQA provides (oracle linking). The label and
    description of each hit are kept for error analysis. The search runs through the SPARQL service in
    batches; if that fails, it falls back to the Action API (wbsearchentities), one name at a time.
    """
    cache = json.loads(SEARCH_CACHE.read_text(encoding="utf-8")) if SEARCH_CACHE.exists() else {}

    def cached(entry) -> bool:
        return isinstance(entry, dict) and entry.get("limit", 0) >= limit

    def save():
        SEARCH_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    todo = sorted({n for n in names if n and not cached(cache.get(n))})
    sparql = SPARQLWrapper(ENDPOINT, agent=USER_AGENT)
    sparql.setReturnFormat(JSON)
    use_api = False
    done = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        if not use_api:
            try:
                for name, hits in _search_sparql(sparql, chunk, limit).items():
                    cache[name] = {"limit": limit, "hits": hits}
                done += len(chunk)
                save()
                time.sleep(1.0)
                continue
            except Exception as e:
                print(f"SPARQL entity search unavailable ({e}); using the Wikidata Action API")
                use_api = True
        for name in chunk:
            try:
                r = _api_get({"action": "wbsearchentities", "search": name, "language": "en",
                              "type": "item", "limit": limit})
            except requests.HTTPError as e:
                save()
                raise RuntimeError(f"Wikidata search failed after {done}/{len(todo)} names ({e}); "
                                   "progress is cached, run again to resume") from e
            hits = [{"id": h["id"], "label": h.get("label", ""), "description": h.get("description", "")}
                    for h in r.json().get("search", [])]
            cache[name] = {"limit": limit, "hits": hits}
            done += 1
            if done % save_every == 0:
                save()
        save()
    return {n: cache[n]["hits"][:limit] for n in names if n and n in cache}
