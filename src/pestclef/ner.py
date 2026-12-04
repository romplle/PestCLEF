import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .data import ENTITY_TYPES, Document, Mention

LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


# ---------------------------------------------------------------- lexicon


class LexiconMatcher:
    """Exact (case-insensitive) dictionary matching of training-set entity forms.

    Forms that are rarely annotated where they occur in the training texts are dropped.
    """

    def __init__(self, docs: list, min_rate: float = 0.35, min_len: int = 3):
        types = defaultdict(Counter)
        for d in docs:
            for m in d.gold_mentions:
                types[m.text.lower()][m.type] += 1
        annotated = Counter()
        occurrences = Counter()
        for d in docs:
            low = d.text.lower()
            spans = {(m.start, m.end) for m in d.gold_mentions}
            for form in types:
                for m in self._finditer(form, low):
                    occurrences[form] += 1
                    annotated[form] += (m.start(), m.end()) in spans
        self.entries = {
            form: c.most_common(1)[0][0]
            for form, c in types.items()
            if len(form) >= min_len and occurrences[form] and annotated[form] / occurrences[form] >= min_rate
        }
        self._forms = sorted(self.entries, key=len, reverse=True)

    @staticmethod
    def _finditer(form: str, low_text: str):
        return re.finditer(r"(?<!\w)" + re.escape(form) + r"(?!\w)", low_text)

    def __call__(self, doc: Document) -> list:
        low = doc.text.lower()
        taken = np.zeros(len(low) + 1, dtype=bool)
        out = []
        for form in self._forms:
            for m in self._finditer(form, low):
                if taken[m.start() : m.end()].any():
                    continue
                taken[m.start() : m.end()] = True
                out.append(Mention(m.start(), m.end(), self.entries[form], doc.text[m.start() : m.end()], 1.0))
        return sorted(out, key=lambda m: m.start)


# ---------------------------------------------------------------- transformer tagger


def _windows(n_tokens: int, size: int, stride: int):
    start = 0
    while True:
        end = min(start + size, n_tokens)
        yield start, end
        if end == n_tokens:
            break
        start += stride


def _token_labels(offsets: list, mentions: list) -> list:
    labels = [LABEL2ID["O"]] * len(offsets)
    owner = [None] * len(offsets)
    for k, m in enumerate(sorted(mentions, key=lambda m: m.end - m.start, reverse=True)):
        idx = [i for i, (a, b) in enumerate(offsets) if b > a and a < m.end and b > m.start]
        if not idx or any(owner[i] is not None for i in idx):
            continue
        for j, i in enumerate(idx):
            owner[i] = k
            labels[i] = LABEL2ID[("B-" if j == 0 else "I-") + m.type]
    return labels


class Tagger:
    def __init__(self, model_name: str, max_len: int = 512, stride: int = 384, bf16: bool = False):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len = max_len
        self.stride = stride
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bf16 = bf16

    def _autocast(self):
        return torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.bf16)

    def _encode(self, doc: Document):
        enc = self.tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = []
        for a, b in enc["offset_mapping"]:
            while a < b and doc.text[a].isspace():
                a += 1
            offsets.append((a, b))
        return enc["input_ids"], offsets

    def _wrap(self, ids: list) -> list:
        return [self.tokenizer.cls_token_id] + ids + [self.tokenizer.sep_token_id]

    def train(self, docs: list, epochs: int = 12, lr: float = 3e-5, batch_size: int = 4, seed: int = 13):
        random.seed(seed)
        torch.manual_seed(seed)
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_name,
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id=LABEL2ID,
            dtype=torch.float32,  # checkpoints may be stored in fp16; AdamW on fp16 weights diverges
        ).to(self.device)
        samples = []
        for d in docs:
            ids, offsets = self._encode(d)
            labels = _token_labels(offsets, d.gold_mentions)
            for a, b in _windows(len(ids), self.max_len - 2, self.stride):
                if b > a:
                    samples.append((self._wrap(ids[a:b]), [-100] + labels[a:b] + [-100]))
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * ((len(samples) + batch_size - 1) // batch_size)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        self.model.train()
        for ep in range(epochs):
            random.shuffle(samples)
            total = 0.0
            skipped = 0
            for i in range(0, len(samples), batch_size):
                batch = samples[i : i + batch_size]
                ids = pad_sequence([torch.tensor(s[0]) for s in batch], True, self.tokenizer.pad_token_id)
                lab = pad_sequence([torch.tensor(s[1]) for s in batch], True, -100)
                mask = pad_sequence([torch.ones(len(s[0]), dtype=torch.long) for s in batch], True, 0)
                with self._autocast():
                    out = self.model(
                        input_ids=ids.to(self.device), attention_mask=mask.to(self.device), labels=lab.to(self.device)
                    )
                if not torch.isfinite(out.loss):
                    skipped += 1
                    opt.zero_grad()
                    continue
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                total += out.loss.item()
            print(
                f"  epoch {ep + 1}/{epochs} loss {total / max(1, len(samples) // batch_size):.4f} skipped {skipped}",
                flush=True,
            )
        self.model.eval()

    def save(self, path: Path):
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: Path) -> "Tagger":
        t = cls(str(path))
        t.model = AutoModelForTokenClassification.from_pretrained(path, dtype=torch.float32).to(t.device).eval()
        return t

    @torch.no_grad()
    def predict(self, doc: Document) -> list:
        ids, offsets = self._encode(doc)
        if not ids:
            return []
        probs = np.zeros((len(ids), len(LABELS)), dtype=np.float32)
        counts = np.zeros(len(ids), dtype=np.float32)
        for a, b in _windows(len(ids), self.max_len - 2, self.stride):
            x = torch.tensor([self._wrap(ids[a:b])], device=self.device)
            with self._autocast():
                logits = self.model(input_ids=x).logits[0, 1:-1].float()
            probs[a:b] += torch.softmax(logits, -1).cpu().numpy()
            counts[a:b] += 1
        probs /= counts[:, None]
        return self._decode(doc, probs, offsets)

    @staticmethod
    def _decode(doc: Document, probs: np.ndarray, offsets: list) -> list:
        pred = probs.argmax(-1)
        out = []
        cur = None  # [type, start_tok, end_tok, scores]
        for i, p in enumerate(pred):
            label = LABELS[p]
            a, b = offsets[i]
            if b <= a:
                continue
            if label == "O":
                if cur:
                    out.append(cur)
                cur = None
                continue
            tag, typ = label.split("-", 1)
            continuing = cur and tag == "I" and cur[0] == typ
            # sub-word continuation of a word already in the current span
            if cur and not continuing and offsets[cur[2]][1] == a and cur[0] == typ:
                continuing = True
            if continuing:
                cur[2] = i
                cur[3].append(probs[i, p])
            else:
                if cur:
                    out.append(cur)
                cur = [typ, i, i, [probs[i, p]]]
        if cur:
            out.append(cur)
        mentions = []
        for typ, s, e, sc in out:
            a, b = offsets[s][0], offsets[e][1]
            text = doc.text[a:b]
            stripped = text.rstrip(" .,;:)")
            b -= len(text) - len(stripped)
            if b > a:
                mentions.append(Mention(a, b, typ, doc.text[a:b], float(np.mean(sc))))
        return mentions


def merge_mentions(primary: list, secondary: list) -> list:
    """Union of two mention lists; secondary mentions overlapping a primary one are dropped."""
    out = list(primary)
    for m in secondary:
        if not any(p.start < m.end and m.start < p.end for p in primary):
            out.append(m)
    return sorted(out, key=lambda m: m.start)


def ner_report(pred: dict, docs: list) -> dict:
    """Exact-span micro P/R/F per entity type."""
    stats = defaultdict(lambda: [0, 0, 0])
    for d in docs:
        g = {(m.start, m.end, m.type) for m in d.gold_mentions}
        p = {(m.start, m.end, m.type) for m in pred[d.doc_id]}
        for t in ENTITY_TYPES + ["ALL"]:
            gt = {x for x in g if t in (x[2], "ALL")}
            pt = {x for x in p if t in (x[2], "ALL")}
            stats[t][0] += len(gt & pt)
            stats[t][1] += len(pt)
            stats[t][2] += len(gt)
    rep = {}
    for t, (tp, np_, ng) in stats.items():
        pr, rc = tp / max(np_, 1), tp / max(ng, 1)
        rep[t] = (round(pr, 3), round(rc, 3), round(2 * pr * rc / max(pr + rc, 1e-9), 3), ng)
    return rep
