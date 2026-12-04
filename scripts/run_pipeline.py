"""Relation-classifier helpers used by scripts/graph_boost.py.

The Kaggle file is built by scripts/graph_boost.py, not by this script's --test flag.
That flag scores every mention from the tagger and writes a different submission.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pestclef.data import PREDICATES, Mention, load_split
from pestclef.metric import doc_scores, macro_f1, per_predicate_report
from pestclef.ner import LexiconMatcher, merge_mentions
from pestclef.nodes import build_nodes
from pestclef.relations import PriorStats, RelationModel, featurize, gold_positive_pairs


def load_ner(tag: str, split: str) -> dict:
    raw = json.loads((ROOT / "outputs" / "ner" / tag / f"{split}.json").read_text(encoding="utf-8"))
    return {k: [Mention(**m) for m in v] for k, v in raw.items()}


def get_mentions(source: str, docs: list, split: str, lexicon: LexiconMatcher) -> dict:
    parts = source.split(",")
    out = {d.doc_id: [] for d in docs}
    for part in parts:
        if part == "gold":
            new = {d.doc_id: list(d.gold_mentions) for d in docs}
        elif part == "lexicon":
            new = {d.doc_id: lexicon(d) for d in docs}
        elif part.startswith("ner:"):
            new = load_ner(part[4:], split)
        else:
            raise ValueError(part)
        out = {k: merge_mentions(out[k], new[k]) if out[k] else new[k] for k in out}
    return out


def decode(keys: list, probs: np.ndarray, thresholds: dict, empty_threshold: float) -> list:
    if len(probs) == 0 or probs.max() < empty_threshold:
        return []
    edges = {}
    for (s, p, o), pr in zip(keys, probs):
        if pr >= thresholds[p]:
            edges[(s.canonical, p, o.canonical)] = pr
    return [{"subject": s, "predicate": p, "object": o} for s, p, o in edges]


def tune(scored: list, dev_docs: list) -> tuple:
    """Global threshold, then per-predicate refinement and an 'empty document' threshold (coordinate ascent)."""
    grid = np.round(np.arange(0.1, 0.96, 0.025), 3)

    def score(th, et):
        preds = {d.doc_id: decode(k, pr, th, et) for d, (k, pr) in zip(dev_docs, scored)}
        return macro_f1(preds, dev_docs)

    best_g = max(grid, key=lambda g: score({p: g for p in PREDICATES}, 0.0))
    th = {p: best_g for p in PREDICATES}
    base = score(th, 0.0)
    print(f"global threshold {best_g}: {base:.4f}")
    for _ in range(2):
        for p in PREDICATES:
            th[p] = max(grid, key=lambda g: (score({**th, p: g}, 0.0), -abs(g - best_g)))
    et = max(np.round(np.arange(0.0, 0.61, 0.05), 2), key=lambda e: (score(th, e), -e))
    print(f"per-predicate thresholds: {th}; empty threshold {et}: {score(th, et):.4f}")
    return th, et


def build_training(docs: list, prior: PriorStats, mention_sets: list):
    """Corpus priors come from the gold mentions; classifier rows from each mention set (e.g. gold, OOF NER)."""
    for d in docs:
        nodes = build_nodes(d, d.gold_mentions)
        prior.add(d, nodes, gold_positive_pairs(d, nodes))
    rows, labels = [], []
    for mentions in mention_sets:
        for d in docs:
            nodes = build_nodes(d, mentions[d.doc_id])
            pos = gold_positive_pairs(d, nodes)
            r, k = featurize(d, nodes, prior)
            rows += r
            labels += [int(x in pos) for x in k]
    return rows, labels


def out_of_sample_mentions(tag: str) -> dict:
    """NER mentions never seen by the tagger that produced them: k-fold OOF on train + predictions on dev."""
    return {**load_ner(tag, "oof"), **load_ner(tag, "dev")}


def training_mentions(spec: str, docs: list) -> list:
    """spec: ','-joined list of 'gold', 'lexicon' or 'oof:<ner tag>'."""
    out = []
    lexicon = None
    for part in spec.split(","):
        if part == "gold":
            out.append({d.doc_id: d.gold_mentions for d in docs})
        elif part == "lexicon":
            if lexicon is None:
                lexicon = LexiconMatcher(docs)
            out.append({d.doc_id: lexicon(d) for d in docs})
        else:
            out.append(out_of_sample_mentions(part.split(":", 1)[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mentions", default="lexicon", help="','-joined: gold | lexicon | ner:<tag>")
    ap.add_argument("--train-mentions", default="gold", help="','-joined: gold | oof:<ner tag>")
    ap.add_argument("--test", action="store_true", help="train on train+dev, predict test, write submission")
    ap.add_argument(
        "--thresholds",
        default=str(ROOT / "outputs" / "thresholds.json"),
        help="decoding thresholds used by --test",
    )
    ap.add_argument("--out", default=str(ROOT / "outputs" / "submission_alltypes.csv"))
    args = ap.parse_args()

    train_splits = ["train", "dev"] if args.test else ["train"]
    eval_split = "test" if args.test else "dev"
    train_docs = [d for s in train_splits for d in load_split(s)]
    eval_docs = load_split(eval_split)

    prior = PriorStats()
    rows, labels = build_training(train_docs, prior, training_mentions(args.train_mentions, train_docs))
    print(f"training pairs: {len(rows)}, positives: {sum(labels)}")
    model = RelationModel()
    model.fit(rows, labels)

    lexicon = LexiconMatcher(train_docs)
    mentions = get_mentions(args.mentions, eval_docs, eval_split, lexicon)
    scored = []
    for d in eval_docs:
        nodes = build_nodes(d, mentions[d.doc_id])
        r, k = featurize(d, nodes, prior)
        scored.append((k, model.predict(r)))

    if not args.test:
        th, et = tune(scored, eval_docs)
        dev_cfg = Path(args.thresholds).with_name("thresholds_dev.json")
        dev_cfg.write_text(json.dumps({"thresholds": th, "empty": et}, indent=1), encoding="utf-8")
        preds = {d.doc_id: decode(k, pr, th, et) for d, (k, pr) in zip(eval_docs, scored)}
        print(f"dev macro F1 (tuned on dev): {macro_f1(preds, eval_docs):.4f}")
        for p, (pr, rc, f, n) in per_predicate_report(preds, eval_docs).items():
            print(f"  {p:14s} P={pr:.3f} R={rc:.3f} F={f:.3f} n={n}")
        return

    cfg = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(["doc_id", "knowledge_graph"])
        n_edges = 0
        for d, (k, pr) in zip(eval_docs, scored):
            edges = decode(k, pr, cfg["thresholds"], cfg["empty"])
            n_edges += len(edges)
            w.writerow([d.doc_id, json.dumps(edges, ensure_ascii=False)])
    print(f"wrote {args.out}: {len(eval_docs)} docs, {n_edges} edges")


if __name__ == "__main__":
    main()
