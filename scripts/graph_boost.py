"""PestCLEF at about 0.5, from the two approaches in the classmate talks.

1. Names. Every type comes from a dictionary of the training annotation.
   A form the training texts never marked is not found.
2. Edges inside the document. Every pair of nodes the schema allows is scored
   by gradient boosting on the 15 features with the largest gain: distance,
   where the names stand, how many nodes the document has, and whether the
   training graph already contains this pair.
3. Edges borrowed from a similar document. The nearest training document by
   word overlap lends an edge when both of its names occur in the new text.

  python scripts/graph_boost.py          # train on train, score on dev
  python scripts/graph_boost.py --test   # train on train+dev, write outputs/submission_kg.csv
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pestclef.data import PREDICATES, load_split
from pestclef.metric import macro_f1, norm_form, per_predicate_report
from pestclef.ner import LexiconMatcher
from pestclef.nodes import build_nodes
from pestclef.relations import PriorStats, RelationModel, featurize
from run_pipeline import build_training, decode

THRESHOLD = 0.4
NEIGHBOR_SIMILARITY = 0.35
WORD = lambda form: re.compile(r"(?<!\w)" + re.escape(form.lower()) + r"(?!\w)")


def occurs(text, form, cache):
    key = form.lower()
    if key not in cache:
        cache[key] = WORD(form).search(text.lower()) is not None
    return cache[key]


def lexicon_mentions(docs, lexicon):
    return {doc.doc_id: lexicon(doc) for doc in docs}


def borrow(doc, neighbor, min_similarity):
    """Edges of the nearest document whose subject and object both occur here."""
    if neighbor is None or neighbor[1] < min_similarity:
        return []
    cache = {}
    edges = {}
    for edge in neighbor[0].knowledge_graph:
        subj = next((f for f in edge["subject"] if occurs(doc.text, f, cache)), None)
        obj = next((f for f in edge["object"] if occurs(doc.text, f, cache)), None)
        if subj and obj:
            edges[(norm_form(subj), edge["predicate"].lower(), norm_form(obj))] = {
                "subject": subj,
                "predicate": edge["predicate"],
                "object": obj,
            }
    return list(edges.values())


def nearest(docs, index_docs, matrix, index_matrix):
    similarity = cosine_similarity(matrix, index_matrix)
    found = {}
    for i, doc in enumerate(docs):
        # a document is not its own neighbor when the index contains it
        order = [j for j in np.argsort(-similarity[i]) if index_docs[j].doc_id != doc.doc_id]
        j = order[0]
        found[doc.doc_id] = (index_docs[j], float(similarity[i, j]))
    return found


def classify(docs, mentions, model, prior, threshold):
    predicted = {}
    for doc in docs:
        rows, keys = featurize(doc, build_nodes(doc, mentions[doc.doc_id]), prior)
        predicted[doc.doc_id] = decode(keys, model.predict(rows), {p: threshold for p in PREDICATES}, 0.0)
    return predicted


def unite(primary, borrowed):
    out = {}
    for doc_id, edges in primary.items():
        seen = {(norm_form(e["subject"]), e["predicate"].lower(), norm_form(e["object"])): e for e in edges}
        for edge in borrowed[doc_id]:
            seen.setdefault((norm_form(edge["subject"]), edge["predicate"].lower(), norm_form(edge["object"])), edge)
        out[doc_id] = list(seen.values())
    return out


def fit(train_docs, train_mentions):
    prior = PriorStats()
    rows, labels = build_training(train_docs, prior, [train_mentions])
    model = RelationModel()
    model.fit(rows, labels)
    print(f"classifier pairs: {len(rows)}, positives: {sum(labels)}")
    return model, prior


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    train_docs, dev_docs = load_split("train"), load_split("dev")

    if not args.test:
        lexicon = LexiconMatcher(train_docs)
        mentions = {**lexicon_mentions(train_docs, lexicon), **lexicon_mentions(dev_docs, lexicon)}
        model, prior = fit(train_docs, {d.doc_id: mentions[d.doc_id] for d in train_docs})
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
        train_matrix = vectorizer.fit_transform(d.text for d in train_docs)
        dev_matrix = vectorizer.transform(d.text for d in dev_docs)
        neighbors = nearest(dev_docs, train_docs, dev_matrix, train_matrix)
        primary = classify(dev_docs, mentions, model, prior, THRESHOLD)
        predicted = unite(
            primary,
            {d.doc_id: borrow(d, neighbors[d.doc_id], NEIGHBOR_SIMILARITY) for d in dev_docs},
        )
        print(f"dev macro F1, classifier {macro_f1(primary, dev_docs):.4f}")
        print(f"dev macro F1, with neighbor {macro_f1(predicted, dev_docs):.4f}")
        for name, (precision, recall, f1, n) in per_predicate_report(predicted, dev_docs).items():
            print(f"  {name:14s} P={precision:.3f} R={recall:.3f} F={f1:.3f} n={n}")
        return

    labeled = train_docs + dev_docs
    lexicon = LexiconMatcher(labeled)
    mentions = lexicon_mentions(labeled + load_split("test"), lexicon)
    model, prior = fit(labeled, {d.doc_id: mentions[d.doc_id] for d in labeled})
    test_docs = load_split("test")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
    index_matrix = vectorizer.fit_transform(d.text for d in labeled)
    test_matrix = vectorizer.transform(d.text for d in test_docs)
    neighbors = nearest(test_docs, labeled, test_matrix, index_matrix)
    predicted = unite(
        classify(test_docs, mentions, model, prior, THRESHOLD),
        {d.doc_id: borrow(d, neighbors[d.doc_id], NEIGHBOR_SIMILARITY) for d in test_docs},
    )
    out = ROOT / "outputs" / "submission_kg.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(["doc_id", "knowledge_graph"])
        for doc in test_docs:
            writer.writerow([doc.doc_id, json.dumps(predicted[doc.doc_id], ensure_ascii=False)])
    print(f"wrote {out}: {len(test_docs)} docs, {sum(len(v) for v in predicted.values())} edges")


if __name__ == "__main__":
    main()
