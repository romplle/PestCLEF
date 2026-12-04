"""Re-implementation of the official PestCLEF 2026 edge-matching macro F1."""

import re


def norm_form(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def norm_predicate(s: str) -> str:
    return re.sub(r"[\s_]+", "", s).lower()


def doc_scores(pred_edges: list, ref_edges: list) -> tuple:
    """Returns (tp, n_pred_after_dedup, n_ref, f1)."""
    if not ref_edges:
        return 0, len(pred_edges), 0, 1.0 if not pred_edges else 0.0
    refs = [
        (norm_predicate(e["predicate"]), {norm_form(f) for f in e["subject"]}, {norm_form(f) for f in e["object"]})
        for e in ref_edges
    ]
    claimed = set()
    tp = fp = 0
    for e in pred_edges:
        p, s, o = norm_predicate(e["predicate"]), norm_form(e["subject"]), norm_form(e["object"])
        matches = [i for i, (rp, rs, ro) in enumerate(refs) if rp == p and s in rs and o in ro]
        if not matches:
            fp += 1
            continue
        free = [i for i in matches if i not in claimed]
        if free:
            claimed.add(free[0])
            tp += 1
        # otherwise a duplicate of an already matched reference edge: discarded
    n_pred = tp + fp
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / len(refs)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, n_pred, len(refs), f1


def macro_f1(predictions: dict, docs: list) -> float:
    """predictions: doc_id -> list of {"subject","predicate","object"} with string values."""
    scores = [doc_scores(predictions.get(d.doc_id, []), d.knowledge_graph)[3] for d in docs]
    return sum(scores) / len(scores)


def per_predicate_report(predictions: dict, docs: list) -> dict:
    """Micro P/R/F per predicate (for diagnostics only)."""
    out = {}
    preds = {norm_predicate(e["predicate"]) for d in docs for e in d.knowledge_graph}
    for p in sorted(preds):
        tp = n_pred = n_ref = 0
        for d in docs:
            pe = [e for e in predictions.get(d.doc_id, []) if norm_predicate(e["predicate"]) == p]
            re_ = [e for e in d.knowledge_graph if norm_predicate(e["predicate"]) == p]
            if not re_:
                n_pred += len(pe)
                continue
            t, n, r, _ = doc_scores(pe, re_)
            tp, n_pred, n_ref = tp + t, n_pred + n, n_ref + r
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_ref if n_ref else 0.0
        out[p] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0, n_ref)
    return out
