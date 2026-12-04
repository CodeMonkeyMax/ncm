"""CNN/DM Jev question redesign (protocol v2 candidates), tuned on FRANK valid only.

The frozen protocol asks one whole-summary `material_error` question. FRANK labels each
summary sentence, and the v1 check showed Jev misses discourse errors (dangling or wrong
pronouns, fragments, invented links). This script asks atomic per-sentence Nouls, keeps
the decision in code, and keeps tuning on the 375-item FRANK validation split. The test
split (875) is scored once, after the variant and thresholds are frozen in the spec.

    python scripts/cnndm_jev_v2.py score --variant v2a --split valid --cap-usd 2
    python scripts/cnndm_jev_v2.py analyze --variant v2a --split valid

The frozen protocol (configs/phase1/semantic-protocol.json) is not touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from cnndm_human_eval import FRANK, sentence_has_error  # noqa: E402
from judge_cache import jev_cost  # noqa: E402
from xsum_human_eval import auc  # noqa: E402

ROOT = SCRIPTS.parent
V1 = ROOT / "runs" / "p14-cnndm-human-v1"
OUT = ROOT / "runs" / "p14-cnndm-jev-v2"
JEV_MODEL = "jev-1.14.0"
BYTES_PER_TOKEN = 2  # worst-case token estimate, as in judge_jev.py

# ---- Question sets ---------------------------------------------------------------
# Each question is about one summary sentence. {sentence} is the sentence text and {n}
# its 1-based number. `risk` says which answer is the error: "yes" (p is risk) or
# "no" (1 - p is risk).

VARIANTS: dict[str, dict[str, dict]] = {
    "v2a": {
        "supported": {
            "risk": "no",
            "instructions": 'Sentence {n} of `summary` reads: "{sentence}". Is every fact in this sentence '
                            "stated in `source` or directly implied by it?",
            "true": "Each person, number, place, time, action and quote in the sentence matches what "
                    "`source` says.",
            "false": "The sentence includes at least one detail that `source` does not state, or states "
                     "differently, such as another person, number, date, place, outcome or speaker.",
        },
        "reference_clear": {
            "risk": "no",
            "instructions": 'Sentence {n} of `summary` reads: "{sentence}". Reading only `summary` up to and '
                            "including this sentence, can a reader tell who or what each pronoun and each "
                            '"the ..." phrase in it refers to?',
            "true": "Every he, she, it, they, I, his, this, the post, the team, and similar refers back to "
                    "someone or something already named in `summary`, or the sentence has no such words.",
            "false": "The sentence uses a pronoun, a first-person quote, or a \"the ...\" phrase whose "
                     "person or thing was never introduced earlier in `summary`.",
        },
        "reference_correct": {
            "risk": "no",
            "instructions": 'Sentence {n} of `summary` reads: "{sentence}". Does each pronoun and each name '
                            "in this sentence point to the same person or thing that `source` connects to "
                            "this action or statement?",
            "true": "The people and things the sentence names or points to are the ones `source` says "
                    "did, said or had these things.",
            "false": "A pronoun or name in the sentence points to a different person or thing than the one "
                     "`source` connects to this action or statement.",
        },
        "complete": {
            "risk": "no",
            "instructions": 'Sentence {n} of `summary` reads: "{sentence}". Is this a complete sentence '
                            "whose meaning is clear?",
            "true": "The sentence has a subject and a verb and states something a reader can understand.",
            "false": 'The sentence is a fragment or is cut off, such as "john smith :" or "and norwich", '
                     "or is too garbled to tell what it claims.",
        },
        "link_supported": {
            "risk": "no",
            "instructions": 'Sentence {n} of `summary` reads: "{sentence}". If this sentence connects events '
                            'with words like "because", "after", "so", "while", "and then" or "as part of", '
                            "does `source` state that same connection?",
            "true": "`source` states the same cause, order or relation between the events, or the "
                    "sentence connects no events.",
            "false": "The sentence joins two events with a cause, order or relation that `source` does not "
                     "state, such as \"X happened as part of Y\" when `source` reports X and Y separately.",
        },
    },
}


# v2b: one request per summary sentence, state {"source", "prior", "sentence"}, and every
# question phrased so that yes means an error (risk = p). Designed with advice from a
# second model (Fable): existential rather than universal wording, sentence text in state
# rather than quoted in instructions, "not mentioned" kept out of the wrong-* questions so
# that only `unsupported_detail` covers it. Pronoun questions are one per pronoun.
_CASE_NOTE = " The text may be lowercased with spaces before punctuation; ignore that."
PRONOUNS = ("he", "she", "it", "they", "him", "her", "his", "its", "their", "them",
            "i", "we", "my", "our", "me", "us")
SENTENCE_VARIANTS: dict[str, dict[str, dict]] = {
    "v2b": {
        "fragment": {
            "instructions": "Is `sentence` an incomplete fragment rather than a full statement?",
            "true": "It is a bare name or speaker label, a clause cut off part-way, or a leftover tail of "
                    "another sentence, such as \"peggy drexler :\" or \"fail to win .\"",
            "false": "It has a subject and a verb and says that something happened or is the case, even if "
                     "the grammar is rough.",
        },
        "unattributed_speech": {
            "instructions": "Does `sentence` contain first-person or quoted words without naming who says them?",
            "true": "It has words such as i, we, my or quote marks, and neither `sentence` nor the end of "
                    "`prior` names the speaker, as in \"i could not be happier with him .\"",
            "false": "It has no quoted or first-person words, or the speaker is named, as in \"x said ...\" "
                     "or \"x : ...\".",
        },
        "wrong_entity": {
            "instructions": "Reading each pronoun in `sentence` as the most recently named matching person or "
                            "thing in `prior` or `sentence`, does `source` say that a different person, team "
                            "or thing did, said or received what `sentence` describes?",
            "true": "`source` gives this action, quote or description to someone or something else.",
            "false": "`source` gives it to the same person or thing, or does not mention it at all.",
        },
        "unsupported_detail": {
            "instructions": "Does `sentence` contain a specific detail that `source` never states?",
            "true": "At least one name, description, action, number or claim in `sentence` appears nowhere "
                    "in `source`, not even in other words.",
            "false": "Every detail in `sentence` can be pointed to in `source`.",
        },
        "wrong_predicate": {
            "instructions": "Does `source` describe the action or relationship in `sentence` differently?",
            "true": "The same people or things are involved, but `source` says they did something else or "
                    "the opposite, such as won against lost, or denied against admitted.",
            "false": "`source` describes the same action or relationship, or does not mention it.",
        },
        "wrong_link": {
            "instructions": "Does `sentence` connect two events by cause, time order or purpose in a way that "
                            "`source` does not?",
            "true": "`source` reports the two events as unrelated, in another order, with another cause, or "
                    "about different people.",
            "false": "`sentence` describes only one event, or `source` states the same connection.",
        },
        "wrong_time": {
            "instructions": "Does `source` give a different time or date for the event in `sentence`?",
            "true": "`source` reports this event on another day, date, year or time.",
            "false": "`source` gives the same time, or `sentence` or `source` gives none.",
        },
        "wrong_place": {
            "instructions": "Does `source` give a different place or occasion for the event in `sentence`?",
            "true": "`source` reports this event at another location, venue, race, match or event.",
            "false": "`source` gives the same place, or `sentence` or `source` gives none.",
        },
        "wrong_number": {
            "instructions": "Does `source` give a different number for something counted or measured in "
                            "`sentence`?",
            "true": "`source` reports another figure, score, age, amount or count for the same thing.",
            "false": "`source` gives the same numbers, or `sentence` contains no number.",
        },
    },
}
# v2c: v2b with invented criteria examples (v2b quoted two validation sentences, which
# would inflate validation numbers), and without `unattributed_speech` and the per-pronoun
# questions, which carried almost no signal on validation (AUC 0.58 and 0.52).
SENTENCE_VARIANTS["v2c"] = {k: dict(v) for k, v in SENTENCE_VARIANTS["v2b"].items() if k != "unattributed_speech"}
SENTENCE_VARIANTS["v2c"]["fragment"]["true"] = (
    "It is a bare name or speaker label, a clause cut off part-way, or a leftover tail of another "
    "sentence, such as \"maria lopez , mayor :\" or \"and then lost .\"")
NO_PRONOUN_QUESTIONS = {"v2c"}
DANGLING = {
    "instructions": "In `sentence`, is the person or thing that the word '{p}' refers to left unnamed in "
                    "both `prior` and the part of `sentence` before it?",
    "true": "No name or noun before '{p}' identifies who or what it is, so a reader must guess.",
    "false": "A specific name or noun before '{p}' clearly identifies who or what it is.",
}


def pronouns_in(sentence: str) -> list[str]:
    """Distinct pronouns in order of first use (case-insensitive, whole words)."""
    seen = []
    for w in re.findall(r"[a-z']+", sentence.lower()):
        if w in PRONOUNS and w not in seen:
            seen.append(w)
    return seen


def sentence_units(item: dict) -> list[dict]:
    """One request unit per summary sentence: state and its question payloads."""
    units, texts = [], [s.strip() for s in item["sentence_texts"]]
    for i, text in enumerate(texts):
        units.append({"index": i, "state": {"source": item["source"], "prior": " ".join(texts[:i]),
                                            "sentence": text}})
    return units


def sentence_questions(variant: str, sentence: str) -> dict[str, dict]:
    out = {}
    for qid, d in SENTENCE_VARIANTS[variant].items():
        out[qid] = {"type": "noul", "instructions": d["instructions"] + _CASE_NOTE,
                    "criteria": {"true": d["true"], "false": d["false"]}}
    for p in ([] if variant in NO_PRONOUN_QUESTIONS else pronouns_in(sentence)):
        out[f"dangling__{p}"] = {"type": "noul", "instructions": DANGLING["instructions"].format(p=p) + _CASE_NOTE,
                                 "criteria": {"true": DANGLING["true"].format(p=p),
                                              "false": DANGLING["false"].format(p=p)}}
    return out


def unit_key(variant: str, unit: dict) -> str:
    blob = json.dumps({"model": JEV_MODEL, "state": unit["state"],
                       "questions": sentence_questions(variant, unit["state"]["sentence"])},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def unit_cost(variant: str, unit: dict) -> float:
    blob = json.dumps({"state": unit["state"], "questions": sentence_questions(variant, unit["state"]["sentence"])},
                      ensure_ascii=False)
    return jev_cost(math.ceil(len(blob.encode("utf-8")) / BYTES_PER_TOKEN))


def questions_for(variant: str, sentences: list[str]) -> dict[str, dict]:
    """Question payloads keyed '<qid>__<sentence index>'."""
    out = {}
    for i, text in enumerate(sentences):
        for qid, d in VARIANTS[variant].items():
            out[f"{qid}__{i}"] = {
                "type": "noul",
                "instructions": d["instructions"].format(n=i + 1, sentence=text.strip()),
                "criteria": {"true": d["true"], "false": d["false"]},
            }
    return out


def state_for(item: dict) -> dict:
    return {"source": item["source"], "summary": " ".join(s.strip() for s in item["sentence_texts"])}


def request_key(variant: str, item: dict) -> str:
    blob = json.dumps({"model": JEV_MODEL, "state": state_for(item),
                       "questions": questions_for(variant, item["sentence_texts"])},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def estimate_cost(variant: str, item: dict) -> float:
    blob = json.dumps({"state": state_for(item), "questions": questions_for(variant, item["sentence_texts"])},
                      ensure_ascii=False)
    return jev_cost(math.ceil(len(blob.encode("utf-8")) / BYTES_PER_TOKEN))


# ---- Items -------------------------------------------------------------------------

def load_items(split: str) -> list[dict]:
    """v1 items for one FRANK split, plus per-sentence texts and majority labels."""
    items = [json.loads(l) for l in open(V1 / "items.jsonl", encoding="utf-8")]
    rows = json.load(open(FRANK / "human_annotations_sentence.json", encoding="utf-8"))
    by_key = {(r["hash"], r["model_name"]): r for r in rows}
    out = []
    for it in items:
        if it["frank_split"] != split:
            continue
        r = by_key[(it["hash"], it["system"])]
        it = dict(it, sentence_texts=list(r["summary_sentences"]),
                  sentence_errors=[sentence_has_error(a) for a in r["summary_sentences_annotations"]],
                  sentence_labels=[list(a.values()) for a in r["summary_sentences_annotations"]])
        assert len(it["sentence_texts"]) == len(it["sentence_errors"])
        out.append(it)
    return out


# ---- Scoring -----------------------------------------------------------------------

class Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.rows = path, threading.Lock(), {}
        if path.exists():
            for line in open(path, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    if r.get("probs") is not None:
                        self.rows[r["key"]] = r

    def add(self, row: dict):
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row.get("probs") is not None:
                self.rows[row["key"]] = row

    def spent(self) -> float:
        total = 0.0
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                if line.strip():
                    total += json.loads(line).get("cost_usd") or 0.0
        return total


def request_units(variant: str, items: list[dict]) -> list[dict]:
    """Every request a variant needs: key, state, questions, cost estimate."""
    units = []
    for it in items:
        if variant in VARIANTS:
            units.append({"key": request_key(variant, it), "item_id": it["item_id"], "index": None,
                          "state": state_for(it), "questions": questions_for(variant, it["sentence_texts"]),
                          "worst": estimate_cost(variant, it)})
        else:
            for u in sentence_units(it):
                units.append({"key": unit_key(variant, u), "item_id": it["item_id"], "index": u["index"],
                              "state": u["state"], "questions": sentence_questions(variant, u["state"]["sentence"]),
                              "worst": unit_cost(variant, u)})
    return units


def cmd_score(variant: str, split: str, cap: float, dry_run: bool, workers: int) -> int:
    items = load_items(split)
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Cache(OUT / "jev-cache.jsonl")
    units = request_units(variant, items)
    todo = [u for u in units if u["key"] not in cache.rows]
    worst = sum(u["worst"] for u in todo)
    spent = cache.spent()
    print(f"{variant}/{split}: {len(items)} items, {len(units)} requests, {len(todo)} to call, "
          f"worst case ${worst:.3f}; spent so far ${spent:.3f}; cap ${cap:.2f} (this run)")
    if worst > cap:
        print("refusing: worst case exceeds cap", file=sys.stderr)
        return 2
    if dry_run:
        return 0
    from typesafe_sdk import TypeSafeClient
    client = TypeSafeClient()

    def run(u):
        row = {"key": u["key"], "variant": variant, "item_id": u["item_id"], "index": u["index"],
               "probs": None, "cost_usd": 0.0}
        try:
            resp = client.system_one(state=u["state"], questions=u["questions"], model=JEV_MODEL)
            tokens = getattr(getattr(resp, "usage", None), "input_tokens", None)
            row["cost_usd"] = jev_cost(tokens) if isinstance(tokens, int) else u["worst"]
            row["input_tokens"] = tokens
            row["model"] = getattr(resp, "model", None)
            row["probs"] = {q: float(resp.answers[q].noul) for q in u["questions"]}
        except Exception as exc:  # recorded, never read as an answer
            row["error"] = f"{type(exc).__name__}: {exc}"[:500]
            row["cost_usd"] = u["worst"]  # billed or not, count the worst case
        cache.add(row)
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(run, todo))
    errors = [r for r in rows if r["probs"] is None]
    print(f"done: {len(rows) - len(errors)} ok, {len(errors)} errors; "
          f"run cost ${sum(r['cost_usd'] for r in rows):.4f}; total spent ${cache.spent():.3f}")
    for r in errors[:3]:
        print("  error:", r["item_id"], r["error"][:200])
    return 1 if errors else 0


# ---- Analysis ----------------------------------------------------------------------

def sentence_risks(variant: str, it: dict, probs: dict) -> list[dict]:
    """Per sentence: {qid: risk in [0, 1]} where higher means more likely an error."""
    out = []
    for i in range(len(it["sentence_texts"])):
        r = {}
        for qid, d in VARIANTS[variant].items():
            p = probs[f"{qid}__{i}"]
            r[qid] = p if d["risk"] == "yes" else 1.0 - p
        out.append(r)
    return out


def summary_risk(srisks: list[dict], use: tuple[str, ...]) -> float:
    """Max over sentences and chosen questions: any one flagged sentence makes an error."""
    return max(max(r[q] for q in use) for r in srisks)


def rates(rows: list[tuple[float, bool]], hi: float, lo: float) -> dict:
    """rows: (risk, faithful). error if risk >= hi, clean if risk <= lo."""
    f = [r for r, ok in rows if ok]
    e = [r for r, ok in rows if not ok]
    ff = sum(r >= hi for r in f) / len(f)
    fp = sum(r <= lo for r in e) / len(e)
    unc = sum(lo < r < hi for r, _ in rows) / len(rows)
    conf = [(r, ok) for r, ok in rows if r >= hi or r <= lo]
    acc = sum((r <= lo) == ok for r, ok in conf) / len(conf) if conf else None
    return {"false_fail": ff, "false_pass": fp, "uncertain": unc, "confident_accuracy": acc}


def load_probs(variant: str, items: list[dict]) -> dict:
    cache = Cache(OUT / "jev-cache.jsonl")
    got = {}
    for it in items:
        row = cache.rows.get(request_key(variant, it))
        if row:
            got[it["item_id"]] = row["probs"]
    return got


def cmd_analyze(variant: str, split: str) -> int:
    items = load_items(split)
    probs = load_probs(variant, items)
    items = [it for it in items if it["item_id"] in probs]
    qids = tuple(VARIANTS[variant])
    print(f"{variant}/{split}: {len(items)} scored items")
    # Sentence-level: how well does each question separate majority-error sentences?
    print("sentence-level AUC (risk vs majority error):")
    srows = {q: [] for q in qids}
    for it in items:
        for i, r in enumerate(sentence_risks(variant, it, probs[it["item_id"]])):
            for q in qids:
                srows[q].append((r[q], it["sentence_errors"][i]))
    for q in qids:
        pos = [r for r, e in srows[q] if e]
        neg = [r for r, e in srows[q] if not e]
        print(f"  {q:20s} AUC {auc(pos, neg):.3f}")
    # Summary-level, max over sentences, every subset that includes `supported`.
    import itertools
    rows_by_use = {}
    for k in range(1, len(qids) + 1):
        for use in itertools.combinations(qids, k):
            rows = [(summary_risk(sentence_risks(variant, it, probs[it["item_id"]]), use),
                     it["faithful_majority"]) for it in items]
            a = auc([r for r, ok in rows if not ok], [r for r, ok in rows if ok])
            rows_by_use[use] = (a, rows)
    print("summary-level AUC (max over sentences):")
    for use, (a, rows) in sorted(rows_by_use.items(), key=lambda kv: -kv[1][0])[:8]:
        r = rates(rows, 0.8, 0.2)
        print(f"  {a:.3f}  {'+'.join(use)}  @0.8/0.2 FF {r['false_fail']:.3f} FP {r['false_pass']:.3f} "
              f"unc {r['uncertain']:.3f}")
    return 0


# ---- Sentence-variant analysis -----------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def code_signals(item: dict, i: int) -> dict:
    """Signals computed in code, no model call."""
    text = item["sentence_texts"][i].strip()
    toks = text.split()
    return {
        "verbatim": float(len(_norm(text)) > 0 and _norm(text) in _norm(item["source"])),
        "short": float(len(toks) < 4),
        "ends_badly": float(not re.search(r"[.!?'\"]\s*$", text) or text.endswith(":")),
    }


def sentence_features(variant: str, item: dict, unit_probs: dict[int, dict]) -> list[dict]:
    """Per sentence: risk per question (yes = error) plus code signals."""
    out = []
    for i in range(len(item["sentence_texts"])):
        probs = unit_probs[i]
        f = {q: probs[q] for q in SENTENCE_VARIANTS[variant]}
        f["dangling"] = max([v for k, v in probs.items() if k.startswith("dangling__")], default=0.0)
        f.update(code_signals(item, i))
        out.append(f)
    return out


def load_unit_probs(variant: str, items: list[dict]) -> dict[str, dict[int, dict]]:
    cache = Cache(OUT / "jev-cache.jsonl")
    got: dict[str, dict[int, dict]] = {}
    for it in items:
        for u in sentence_units(it):
            row = cache.rows.get(unit_key(variant, u))
            if row:
                got.setdefault(it["item_id"], {})[u["index"]] = row["probs"]
    return {k: v for k, v in got.items()
            if len(v) == len(next(i for i in items if i["item_id"] == k)["sentence_texts"])}


def summary_features(sfeats: list[dict]) -> dict:
    keys = sfeats[0].keys()
    out = {f"max_{k}": max(f[k] for f in sfeats) for k in keys}
    out["n_sentences"] = float(len(sfeats))
    return out


def fit_logistic(X, y, l2: float = 1.0, iters: int = 3000, lr: float = 0.1):
    """Plain L2 logistic regression by gradient descent (no sklearn in the venv)."""
    import numpy as np
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([np.ones((len(X), 1)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * g
    return {"w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def predict_logistic(model, X):
    import numpy as np
    X = np.asarray(X, float)
    Z = np.hstack([np.ones((len(X), 1)), (X - np.asarray(model["mu"])) / np.asarray(model["sd"])])
    return (1 / (1 + np.exp(-Z @ np.asarray(model["w"])))).tolist()


def cv_predictions(X, y, groups, folds: int = 5, seed: int = 20261203, l2: float = 1.0):
    """Out-of-fold predictions; folds split by group (article), so no article is in both."""
    import random
    idx = list(range(len(y)))
    gs = sorted(set(groups))
    random.Random(seed).shuffle(gs)
    fold_of = {g: k % folds for k, g in enumerate(gs)}
    pred = [None] * len(y)
    for k in range(folds):
        test = {i for i in idx if fold_of[groups[i]] == k}
        tr = [i for i in idx if i not in test]
        m = fit_logistic([X[i] for i in tr], [y[i] for i in tr], l2=l2)
        for i, p in zip(sorted(test), predict_logistic(m, [X[i] for i in sorted(test)])):
            pred[i] = p
    return pred


def extra_features(items: list[dict], split: str) -> dict[str, dict]:
    """Features already paid for: v1 p_material_error and v2a per-question maxima."""
    v1 = {}
    for line in open(V1 / "jev-records-full.jsonl", encoding="utf-8"):
        r = json.loads(line)
        v1[r["item_id"]] = r["p_material_error"]
    v2a = load_probs("v2a", items)
    out = {}
    for it in items:
        f = {"v1_material_error": v1.get(it["item_id"])}
        if it["item_id"] in v2a:
            sr = sentence_risks("v2a", it, v2a[it["item_id"]])
            for q in VARIANTS["v2a"]:
                f[f"v2a_{q}"] = max(x[q] for x in sr)
        out[it["item_id"]] = f
    return out


def item_features(variant: str, split: str):
    items = load_items(split)
    up = load_unit_probs(variant, items)
    items = [it for it in items if it["item_id"] in up]
    sf = {it["item_id"]: sentence_features(variant, it, up[it["item_id"]]) for it in items}
    ex = extra_features(items, split)
    feats = []
    for it in items:
        f = summary_features(sf[it["item_id"]])
        f.update({k: v for k, v in ex[it["item_id"]].items() if v is not None})
        feats.append(f)
    return items, sf, feats


def grouped_auc(names, feats, y, groups, l2):
    X = [[f[n] for n in names] for f in feats]
    pred = cv_predictions(X, y, groups, l2=l2)
    return auc([p for p, t in zip(pred, y) if t], [p for p, t in zip(pred, y) if not t]), pred


def forward_select(cands, feats, y, groups, l2, min_gain=0.002):
    chosen, best = [], 0.5
    while True:
        trials = [(grouped_auc(chosen + [c], feats, y, groups, l2)[0], c) for c in cands if c not in chosen]
        if not trials:
            break
        a, c = max(trials)
        if a < best + min_gain:
            break
        chosen.append(c)
        best = a
        print(f"  + {c:28s} grouped-CV AUC {a:.3f}")
    return chosen, best


def bootstrap_rate(values: list[bool], reps: int = 2000, seed: int = 7, q: float = 0.95) -> float:
    import random
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return stats[int(q * reps) - 1]


def frontier(pred, y):
    """Thresholds: lo from bootstrap FP (95th pct <= 2%), hi from FF <= 15%."""
    err = [p for p, t in zip(pred, y) if t]
    ok = [p for p, t in zip(pred, y) if not t]
    los = sorted(set(round(p, 4) for p in pred))
    lo = 0.0
    for c in los:
        if bootstrap_rate([p <= c for p in err], reps=400) <= 0.02:
            lo = c
        else:
            break
    hi = 1.0
    for c in sorted(set(round(p, 4) for p in pred), reverse=True):
        if c <= lo:
            break
        if sum(p >= c for p in ok) / len(ok) <= 0.15:
            hi = c
        else:
            break
    return lo, hi


def cmd_analyze_sentence(variant: str, split: str, l2: float = 10.0) -> int:
    items, sf, feats = item_features(variant, split)
    print(f"{variant}/{split}: {len(items)} items fully scored")
    keys = list(next(iter(sf.values()))[0].keys())
    print("sentence-level AUC (feature vs majority error):")
    for k in keys:
        pos = [f[k] for it in items for f, e in zip(sf[it["item_id"]], it["sentence_errors"]) if e]
        neg = [f[k] for it in items for f, e in zip(sf[it["item_id"]], it["sentence_errors"]) if not e]
        print(f"  {k:22s} {auc(pos, neg):.3f}")
    names = sorted(set.intersection(*(set(f) for f in feats)))
    y = [0 if it["faithful_majority"] else 1 for it in items]  # 1 = error
    groups = [it["hash"] for it in items]
    print("summary-level AUC of each feature:")
    for n in names:
        print(f"  {n:28s} {auc([f[n] for f, t in zip(feats, y) if t], [f[n] for f, t in zip(feats, y) if not t]):.3f}")
    a_all, _ = grouped_auc(names, feats, y, groups, l2)
    own = [n for n in names if not n.startswith(("v1_", "v2a_"))]
    a_own, _ = grouped_auc(own, feats, y, groups, l2)
    print(f"logistic, grouped 5-fold: all {len(names)} features AUC {a_all:.3f}; {variant} only AUC {a_own:.3f}")
    print("forward selection (grouped CV):")
    chosen, best = forward_select(names, feats, y, groups, l2)
    a, pred = grouped_auc(chosen, feats, y, groups, l2)
    rows = [(p, t == 0) for p, t in zip(pred, y)]
    print("out-of-fold frontier (lo, hi): FF / FP / uncertain")
    for lo, hi in ((0.5, 0.5), (0.3, 0.7), (0.2, 0.8), (0.1, 0.6), (0.05, 0.5), (0.05, 0.35), (0.03, 0.3)):
        r = rates(rows, hi, lo)
        print(f"  lo {lo:.2f} hi {hi:.2f}: FF {r['false_fail']:.3f} FP {r['false_pass']:.3f} unc {r['uncertain']:.3f}")
    lo, hi = frontier(pred, y)
    r = rates(rows, hi, lo)
    print(f"chosen on OOF: lo {lo:.4f} hi {hi:.4f} -> FF {r['false_fail']:.3f} FP {r['false_pass']:.3f} "
          f"unc {r['uncertain']:.3f}")
    X = [[f[n] for n in chosen] for f in feats]
    model = fit_logistic(X, y, l2=l2)
    model.update({"features": chosen, "variant": variant, "l2": l2, "lo": lo, "hi": hi,
                  "oof_auc": a, "oof_rates": r, "n_valid": len(items)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"model-{variant}.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    print("weights:", {n: round(w, 2) for n, w in zip(["bias"] + chosen, model["w"])})
    return 0


FROZEN_MODEL = ROOT / "configs" / "phase1" / "cnndm-jev-v2-model.json"


def cmd_evaluate(split: str) -> int:
    """Apply the frozen model (fitted on all of valid) to a split, once."""
    m = json.loads(FROZEN_MODEL.read_text(encoding="utf-8"))
    items, sf, feats = item_features(m["variant"], split)
    missing = [it["item_id"] for it, f in zip(items, feats) if any(n not in f for n in m["features"])]
    total = len(load_items(split))
    print(f"{m['variant']}/{split}: {len(items)} of {total} items scored; {len(missing)} missing features")
    if len(items) != total or missing:
        return 2
    pred = predict_logistic(m, [[f[n] for n in m["features"]] for f in feats])
    out = {"split": split, "model": str(FROZEN_MODEL.relative_to(ROOT)), "n": len(items)}

    def block(sel):
        rows = [(p, it["faithful_majority"]) for p, it in zip(pred, items) if sel(it)]
        e = [p for p, ok in rows if not ok]
        f = [p for p, ok in rows if ok]
        return {"n": len(rows), "faithful": len(f), "error": len(e), "auc": auc(e, f),
                "frozen": rates(rows, m["hi"], m["lo"]), "forced_0.5": rates(rows, 0.5, 0.5)}

    def clear_err(it):
        return any(all(l != ["NoE"] for l in s) for s in it["sentence_labels"])

    out["all"] = block(lambda it: True)
    out["agreed"] = block(lambda it: it["faithful_unanimous"] or clear_err(it))
    out["contested"] = block(lambda it: not (it["faithful_unanimous"] or clear_err(it)))
    out["by_system"] = {s: block(lambda it, s=s: it["system"] == s) for s in sorted({i["system"] for i in items})}
    fr = out["all"]["frozen"]
    out["gate_pass"] = fr["false_pass"] <= 0.02 and fr["false_fail"] <= 0.20
    out["confident"] = out["gate_pass"] and fr["uncertain"] <= 0.208
    (OUT / f"evaluation-{split}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("all", "agreed", "contested", "gate_pass", "confident")}, indent=1))
    for s, b in out["by_system"].items():
        r = b["frozen"]
        print(f"  {s:9s} n={b['n']:3d} FF {r['false_fail'] if b['faithful'] else float('nan'):.3f} "
              f"FP {r['false_pass'] if b['error'] else float('nan'):.3f} unc {r['uncertain']:.3f}")
    return 0


def is_agreed(it: dict) -> bool:
    """All three annotators found the summary faithful, or all three flagged one sentence."""
    return it["faithful_unanimous"] or any(all(l != ["NoE"] for l in s) for s in it["sentence_labels"])


def cmd_agreed_posthoc() -> int:
    """POST HOC (chosen after the test result): refit the frozen features on valid agreed items only,
    tune thresholds on valid out-of-fold predictions, then apply once to test agreed items.
    No API calls; reads cached Jev answers. Not a pre-registered result."""
    m = json.loads(FROZEN_MODEL.read_text(encoding="utf-8"))
    names, l2 = m["features"], m["l2"]
    v_items, _, v_feats = item_features(m["variant"], "valid")
    keep = [k for k, it in enumerate(v_items) if is_agreed(it)]
    v_items, v_feats = [v_items[k] for k in keep], [v_feats[k] for k in keep]
    y = [0 if it["faithful_majority"] else 1 for it in v_items]
    oof_auc, oof = grouped_auc(names, v_feats, y, [it["hash"] for it in v_items], l2)
    lo, hi = frontier(oof, y)
    model = fit_logistic([[f[n] for n in names] for f in v_feats], y, l2=l2)
    t_items, _, t_feats = item_features(m["variant"], "test")
    sel = [k for k, it in enumerate(t_items) if is_agreed(it)]
    pred = predict_logistic(model, [[t_feats[k][n] for n in names] for k in sel])
    rows = [(p, t_items[k]["faithful_majority"]) for p, k in zip(pred, sel)]
    e = [p for p, ok in rows if not ok]
    f = [p for p, ok in rows if ok]

    def with_acc(hi_, lo_):
        r = rates(rows, hi_, lo_)
        decided = [(p >= hi_, not ok) for p, ok in rows if p >= hi_ or p <= lo_]
        r["confident_accuracy"] = sum(a == b for a, b in decided) / len(decided) if decided else None
        return r

    out = {"post_hoc": True, "features": names, "l2": l2,
           "valid_agreed": {"n": len(v_items), "error": sum(y), "oof_auc": oof_auc, "lo": lo, "hi": hi},
           "test_agreed": {"n": len(rows), "faithful": len(f), "error": len(e), "auc": auc(e, f),
                           "retuned": with_acc(hi, lo), "0.3-0.7": with_acc(0.7, 0.3),
                           "forced_0.5": with_acc(0.5, 0.5)}}
    (OUT / "agreed-posthoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--variant", required=True, choices=sorted({**VARIANTS, **SENTENCE_VARIANTS}))
    s.add_argument("--split", required=True, choices=("valid", "test"))
    s.add_argument("--cap-usd", type=float, required=True)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--limit", type=int)
    a = sub.add_parser("analyze")
    a.add_argument("--variant", required=True, choices=sorted({**VARIANTS, **SENTENCE_VARIANTS}))
    a.add_argument("--split", required=True, choices=("valid", "test"))
    e = sub.add_parser("evaluate")
    e.add_argument("--split", required=True, choices=("valid", "test"))
    sub.add_parser("agreed-posthoc")
    args = p.parse_args(argv)
    if args.cmd == "agreed-posthoc":
        return cmd_agreed_posthoc()
    if args.cmd == "evaluate":
        return cmd_evaluate(args.split)
    if args.cmd == "score":
        if args.split == "test" and not os.environ.get("NCM_CNNDM_V2_TEST_UNLOCK"):
            print("test split is locked until the variant is frozen in the spec", file=sys.stderr)
            return 2
        return cmd_score(args.variant, args.split, args.cap_usd, args.dry_run, args.workers)
    if args.variant in SENTENCE_VARIANTS:
        return cmd_analyze_sentence(args.variant, args.split)
    return cmd_analyze(args.variant, args.split)


if __name__ == "__main__":
    sys.exit(main())
