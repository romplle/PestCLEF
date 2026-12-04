import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .data import Document, Mention

PLANT_HEADS = {
    "tree", "trees", "plant", "plants", "crop", "crops", "plantation", "plantations", "orchard", "orchards",
    "cultivation", "cultivations", "grove", "groves", "field", "fields", "vineyard", "vineyards", "seedlings",
    "production", "sector", "farms", "varieties", "variety", "leaves", "fruits", "fruit",
}


def norm_key(s: str) -> str:
    s = re.sub(r"\s+", " ", s.lower()).strip(" .,;:'\"()")
    s = re.sub(r"^(the|a|an) ", "", s)
    words = s.split(" ")
    w = words[-1]
    if len(w) > 4:
        if w.endswith("ies"):
            w = w[:-3] + "y"
        elif w.endswith("oes"):
            w = w[:-2]
        elif w.endswith("s") and not w.endswith(("ss", "us", "is", "ys")):
            w = w[:-1]
    words[-1] = w
    return " ".join(words)


def plant_head_key(key: str) -> str:
    words = key.split(" ")
    while len(words) > 1 and (words[-1] in PLANT_HEADS or norm_key(words[-1]) in PLANT_HEADS):
        words = words[:-1]
    return " ".join(words)


def _initials(words: list) -> str:
    return "".join(w[0] for w in words if w and w[0].isalnum()).lower()


@dataclass(eq=False)
class Node:
    type: str
    mentions: list = field(default_factory=list)

    @property
    def forms(self) -> list:
        return sorted({m.text for m in self.mentions})

    @property
    def canonical(self) -> str:
        counts = Counter(m.text for m in self.mentions)
        return max(counts, key=lambda f: (counts[f], len(f)))

    @property
    def key(self) -> str:
        return norm_key(self.canonical)


class NormLexicon:
    """normalized surface form (+type) -> normalization ids, learned from the training annotation."""

    def __init__(self, docs: list):
        self.ids = defaultdict(Counter)
        for d in docs:
            for m in d.gold_mentions:
                for i in m.norm_ids:
                    self.ids[(m.type, norm_key(m.text))][i] += 1

    def lookup(self, m: Mention) -> set:
        if m.norm_ids:
            return set(m.norm_ids)
        c = self.ids.get((m.type, norm_key(m.text)))
        return {c.most_common(1)[0][0]} if c else set()


def build_nodes(doc: Document, mentions: list, lexicon: NormLexicon = None, gold_coref: bool = False) -> list:
    n = len(mentions)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    first_by = {}

    def link(key, i):
        if key in first_by:
            union(i, first_by[key])
        else:
            first_by[key] = i

    for i, m in enumerate(mentions):
        k = norm_key(m.text)
        link(("form", m.type, k), i)
        if m.type == "Plant":
            link(("form", m.type, plant_head_key(k)), i)
        if lexicon:
            for nid in lexicon.lookup(m):
                link(("id", m.type, nid), i)
        sp = re.match(r"^([A-Z])\.\s*([a-z]+)", m.text)
        if sp:
            link(("species", m.type, sp.group(1).lower(), sp.group(2)), i)
        else:
            sp = re.match(r"^([A-Z])[a-z]+\s+([a-z]+)", m.text)
            if sp:
                link(("species", m.type, sp.group(1).lower(), sp.group(2)), i)

    # abbreviations: an all-caps-ish mention whose letters are the initials of another mention of the same type
    by_type = defaultdict(list)
    for i, m in enumerate(mentions):
        by_type[m.type].append(i)
    for typ, idx in by_type.items():
        longs = {}
        for i in idx:
            words = re.findall(r"[A-Za-z0-9]+", mentions[i].text)
            if len(words) >= 2:
                longs.setdefault(_initials(words), i)
        for i in idx:
            t = mentions[i].text.strip()
            if re.fullmatch(r"[A-Za-z0-9\-]{2,8}", t) and sum(c.isupper() for c in t) >= 2:
                j = longs.get(t.replace("-", "").lower())
                if j is not None:
                    union(i, j)

    if gold_coref:
        pos = {m.id: i for i, m in enumerate(mentions)}
        for chain in doc.gold_corefs:
            ids = [pos[c] for c in chain if c in pos]
            for a in ids[1:]:
                union(a, ids[0])

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(mentions[i])
    return [Node(ms[0].type, sorted(ms, key=lambda m: m.start)) for ms in groups.values()]
