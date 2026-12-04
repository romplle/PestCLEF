import math
import re
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import ENTITY_TYPES, PREDICATES, SCHEMA, Document
from .metric import norm_form
from .nodes import Node

CUE_WORDS = {
    "in": r"\bin\b", "on": r"\bon\b", "of": r"\bof\b", "from": r"\bfrom\b", "by": r"\bby\b", "at": r"\bat\b",
    "and": r"\band\b", "since": r"\bsince\b", "during": r"\bduring\b",
    "via": r"\b(via|through|with)\b",
    "transmit": r"transmi|vector|carri|spread|inocul",
    "cause": r"caus|agent|responsible|due to|pathogen",
    "affect": r"affect|attack|infect|damag|threat|devastat|kill|symptom|susceptib",
    "host": r"\bhost|feed|found|detect|isolat|present|record|report|identif|outbreak|confirm",
    "disperse": r"dispers|movement|import|trade|transport|introduc|material|pathway",
    "negation": r"\b(no|not|free|absent|never|without)\b",
}
CUE_RE = {k: re.compile(v, re.I) for k, v in CUE_WORDS.items()}
PREP_RE = re.compile(r"(in|on|at|since|during|for|from|until|by|between|before|after|last|this|early|late)\b", re.I)
YEAR_RE = re.compile(r"\b(1[89]|20)\d\d\b")


def _edge_key(node: Node) -> str:
    return node.key


class PriorStats:
    """Corpus-level counts of how often a node key participates in an edge, with leave-one-doc-out."""

    def __init__(self):
        self.total = Counter()
        self.per_doc = {}

    @staticmethod
    def _doc_counts(doc: Document, nodes: list, positives: set) -> Counter:
        c = Counter()
        seen_nodes = {(n.type, _edge_key(n)) for n in nodes}
        for t, k in seen_nodes:
            c[("node", t, k)] += 1
        for s, p, o in positives:
            c[("subj", p, _edge_key(s))] += 1
            c[("obj", p, _edge_key(o))] += 1
            c[("pair", p, _edge_key(s), _edge_key(o))] += 1
        return c

    def add(self, doc: Document, nodes: list, positives: set):
        c = self._doc_counts(doc, nodes, positives)
        self.per_doc[doc.doc_id] = c
        self.total.update(c)

    def get(self, doc_id: str, key: tuple) -> int:
        own = self.per_doc.get(doc_id)
        return self.total[key] - (own[key] if own else 0)


def gold_positive_pairs(doc: Document, nodes: list) -> set:
    """Node pairs whose (canonical) forms would match a reference edge under the official metric."""
    refs = {}
    for e in doc.knowledge_graph:
        refs.setdefault(e["predicate"], []).append(
            ({norm_form(f) for f in e["subject"]}, {norm_form(f) for f in e["object"]})
        )
    out = set()
    for p, (stypes, otypes) in SCHEMA.items():
        for s in nodes:
            if s.type not in stypes:
                continue
            for o in nodes:
                if o is s or o.type not in otypes:
                    continue
                cs, co = norm_form(s.canonical), norm_form(o.canonical)
                if any(cs in rs and co in ro for rs, ro in refs.get(p, [])):
                    out.add((s, p, o))
    return out


def candidates(nodes: list):
    for p, (stypes, otypes) in SCHEMA.items():
        for s in nodes:
            if s.type not in stypes:
                continue
            for o in nodes:
                if o is not s and o.type in otypes:
                    yield s, p, o


def _node_feats(doc: Document, node: Node, same_type_nodes: list, prefix: str) -> dict:
    L = max(len(doc.text), 1)
    counts = sorted((len(n.mentions) for n in same_type_nodes), reverse=True)
    first = node.mentions[0].start
    firsts = sorted(n.mentions[0].start for n in same_type_nodes)
    return {
        f"{prefix}_n_mentions": len(node.mentions),
        f"{prefix}_n_forms": len(node.forms),
        f"{prefix}_freq_rank": counts.index(len(node.mentions)),
        f"{prefix}_first_rank": firsts.index(first),
        f"{prefix}_first_pos": first / L,
        f"{prefix}_in_title": int(doc.paragraph_of(first) == 0),
        f"{prefix}_n_same_type": len(same_type_nodes),
        f"{prefix}_score": float(np.mean([m.score for m in node.mentions])),
        f"{prefix}_len": len(node.canonical),
        f"{prefix}_upper": int(node.canonical[:1].isupper()),
    }


def featurize(doc: Document, nodes: list, prior: PriorStats) -> tuple:
    by_type = {t: [n for n in nodes if n.type == t] for t in ENTITY_TYPES}
    node_feats = {id(n): _node_feats(doc, n, by_type[n.type], "x") for n in nodes}
    sent = {id(m): doc.sentence_of(m.start) for n in nodes for m in n.mentions}
    par = {id(m): doc.paragraph_of(m.start) for n in nodes for m in n.mentions}
    n_sent = max(doc.n_sentences, 1)

    # for every mention: nearest mention of each type (to compute "is nearest" features)
    all_m = sorted(((m, n) for n in nodes for m in n.mentions), key=lambda x: x[0].start)

    def nearest_node(m, otypes):
        best, bd = None, None
        for m2, n2 in all_m:
            if n2.type in otypes and m2 is not m:
                d = abs(m2.start - m.start)
                if bd is None or d < bd:
                    best, bd = n2, d
        return best

    nodes_in_sent = {}
    for m, n in all_m:
        nodes_in_sent.setdefault(sent[id(m)], set()).add(n)

    nearest_cache = {}
    rows, keys = [], []
    for s, p, o in candidates(nodes):
        stypes, otypes = SCHEMA[p]
        best = None
        n_same_sent = n_adj = n_same_par = 0
        for ms in s.mentions:
            for mo in o.mentions:
                sd = abs(sent[id(ms)] - sent[id(mo)])
                cd = mo.start - ms.end if mo.start >= ms.end else ms.start - mo.end
                n_same_sent += sd == 0
                n_adj += sd == 1
                n_same_par += par[id(ms)] == par[id(mo)]
                if best is None or (sd, abs(cd)) < (best[0], abs(best[1])):
                    best = (sd, cd, ms, mo)
        sd, cd, ms, mo = best
        sent_nodes = nodes_in_sent.get(sent[id(ms)], set()) if sd == 0 else set()
        between = doc.text[min(ms.end, mo.end) : max(ms.start, mo.start)] if sd == 0 else ""
        n_between = sum(1 for m2, _ in all_m if m2.start >= min(ms.end, mo.end) and m2.end <= max(ms.start, mo.start))
        s_sent_text = doc.text[slice(*doc.sentence_span(sent[id(ms)]))]

        def nearest_hits(src, dst, types):
            hits = 0
            for m in src.mentions:
                k = (id(m), tuple(sorted(types)))
                if k not in nearest_cache:
                    nearest_cache[k] = nearest_node(m, types)
                hits += nearest_cache[k] is dst
            return hits

        f = {
            "predicate": PREDICATES.index(p),
            "s_type": ENTITY_TYPES.index(s.type),
            "o_type": ENTITY_TYPES.index(o.type),
            "min_sent_dist": min(sd, 20),
            "min_char_dist": math.log1p(abs(cd)),
            "s_before_o": int(ms.start < mo.start),
            "n_same_sent": n_same_sent,
            "n_adj_sent": n_adj,
            "n_same_par": n_same_par,
            "frac_s_with_o_in_sent": n_same_sent / len(s.mentions),
            "n_between_mentions": n_between,
            "sent_n_subj_cands": sum(1 for n in sent_nodes if n.type in stypes),
            "sent_n_obj_cands": sum(1 for n in sent_nodes if n.type in otypes),
            "o_starts_prep": int(bool(PREP_RE.match(o.canonical))),
            "o_has_year": int(bool(YEAR_RE.search(o.canonical))),
            "o_n_words": len(o.canonical.split()),
            "s_all_caps": int(s.canonical.isupper()),
            "o_nearest_to_s": nearest_hits(s, o, otypes) / len(s.mentions),
            "s_nearest_to_o": nearest_hits(o, s, stypes) / len(o.mentions),
            "doc_sents": math.log1p(n_sent),
            "n_nodes": len(nodes),
            "prior_subj": prior.get(doc.doc_id, ("subj", p, _edge_key(s))),
            "prior_obj": prior.get(doc.doc_id, ("obj", p, _edge_key(o))),
            "prior_pair": prior.get(doc.doc_id, ("pair", p, _edge_key(s), _edge_key(o))),
            "prior_s_seen": prior.get(doc.doc_id, ("node", s.type, _edge_key(s))),
            "prior_o_seen": prior.get(doc.doc_id, ("node", o.type, _edge_key(o))),
        }
        f["prior_subj_rate"] = f["prior_subj"] / (f["prior_s_seen"] + 1)
        f["prior_obj_rate"] = f["prior_obj"] / (f["prior_o_seen"] + 1)
        for k, rx in CUE_RE.items():
            f[f"between_{k}"] = int(bool(rx.search(between)))
            f[f"sent_{k}"] = int(bool(rx.search(s_sent_text)))
        f.update({k.replace("x_", "s_", 1): v for k, v in node_feats[id(s)].items()})
        f.update({k.replace("x_", "o_", 1): v for k, v in node_feats[id(o)].items()})
        rows.append({name: f[name] for name in KEPT_FEATURES})
        keys.append((s, p, o))
    return rows, keys


# Largest gain on the 80-feature model trained on train. Together they hold 0.68 of that gain.
KEPT_FEATURES = (
    "min_char_dist",
    "prior_pair",
    "s_first_pos",
    "o_first_pos",
    "min_sent_dist",
    "n_nodes",
    "s_n_same_type",
    "doc_sents",
    "o_type",
    "s_freq_rank",
    "o_n_same_type",
    "s_len",
    "prior_subj_rate",
    "o_len",
    "prior_subj",
)
CATEGORICAL = ["predicate", "s_type", "o_type"]


class RelationModel:
    def __init__(self, params: dict = None, num_rounds: int = 600):
        self.params = params or {
            "objective": "binary",
            "learning_rate": 0.02,
            "num_leaves": 63,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "seed": 7,
        }
        self.num_rounds = num_rounds
        self.booster = None
        self.columns = None

    def fit(self, rows: list, labels: list):
        X = pd.DataFrame(rows)
        self.columns = list(X.columns)
        categorical = [name for name in CATEGORICAL if name in self.columns]
        ds = lgb.Dataset(X, label=np.asarray(labels), categorical_feature=categorical)
        self.booster = lgb.train(self.params, ds, num_boost_round=self.num_rounds)

    def predict(self, rows: list) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        X = pd.DataFrame(rows)[self.columns]
        return self.booster.predict(X)
