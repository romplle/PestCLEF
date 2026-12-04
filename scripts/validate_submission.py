"""Sanity checks of the Kaggle submission file."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pestclef.data import PREDICATES, load_split


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "submission_kg.csv"
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    test_ids = {d.doc_id for d in load_split("test")}
    assert {r["doc_id"] for r in rows} == test_ids, "doc ids do not match the test set"
    preds = Counter()
    sizes = []
    for r in rows:
        kg = json.loads(r["knowledge_graph"])
        sizes.append(len(kg))
        for e in kg:
            assert set(e) == {"subject", "predicate", "object"}, e
            assert all(isinstance(v, str) and v for v in e.values()), e
            assert e["predicate"] in PREDICATES, e
            preds[e["predicate"]] += 1
    print(f"OK: {len(rows)} docs, {sum(sizes)} edges, {sum(s == 0 for s in sizes)} empty graphs")
    print("edges per predicate:", dict(preds))


if __name__ == "__main__":
    main()
