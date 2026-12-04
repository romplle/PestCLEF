"""Train the transformer NER tagger and cache its predictions.

  python scripts/train_ner.py --model models/hf/deberta-v3-large --train train --predict dev --lr 1.5e-5 --bf16
  python scripts/train_ner.py --model models/hf/deberta-v3-large --train train dev --predict test --lr 1.5e-5 --bf16
  # out-of-fold predictions on the training documents:
  python scripts/train_ner.py --model models/hf/deberta-v3-large --train train --kfold 5 --lr 1.5e-5 --bf16
"""

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pestclef.data import load_split
from pestclef.ner import Tagger, ner_report


def dump(preds: dict, path: Path):
    path.write_text(json.dumps({k: [asdict(m) for m in v] for k, v in preds.items()}, ensure_ascii=False), encoding="utf-8")


def report(preds: dict, docs: list, name: str):
    for t, r in ner_report(preds, docs).items():
        print(f"{name} {t:22s} P={r[0]:.3f} R={r[1]:.3f} F={r[2]:.3f} n={r[3]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hf/deberta-v3-large")
    ap.add_argument("--train", nargs="+", default=["train"])
    ap.add_argument("--predict", nargs="*", default=[])
    ap.add_argument("--kfold", type=int, default=0, help="if >0, write out-of-fold predictions for the train docs")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast")
    ap.add_argument("--tag", default=None, help="name of the output folder (default derived from model/train)")
    args = ap.parse_args()

    tag = args.tag or f"{Path(args.model).name}__{'+'.join(args.train)}"
    out_dir = ROOT / "outputs" / "ner" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    train_docs = [d for s in args.train for d in load_split(s)]

    def fit(docs):
        tagger = Tagger(args.model, bf16=args.bf16)
        tagger.train(docs, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=args.seed)
        return tagger

    if args.kfold:
        order = list(range(len(train_docs)))
        random.Random(args.seed).shuffle(order)
        oof = {}
        for k in range(args.kfold):
            held = {train_docs[i].doc_id for i in order[k :: args.kfold]}
            print(f"fold {k + 1}/{args.kfold}: {len(held)} held-out docs", flush=True)
            tagger = fit([d for d in train_docs if d.doc_id not in held])
            for d in train_docs:
                if d.doc_id in held:
                    oof[d.doc_id] = tagger.predict(d)
        dump(oof, out_dir / "oof.json")
        report(oof, train_docs, "oof")

    if args.predict:
        tagger = fit(train_docs)
        tagger.save(ROOT / "models" / "ner" / tag)
        for split in args.predict:
            docs = load_split(split)
            preds = {d.doc_id: tagger.predict(d) for d in docs}
            dump(preds, out_dir / f"{split}.json")
            if docs[0].gold_mentions:
                report(preds, docs, split)


if __name__ == "__main__":
    main()
