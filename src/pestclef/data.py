import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

ENTITY_TYPES = ["Pest", "Plant", "Disease", "Vector", "Dissemination_pathway", "Location", "Date"]

# predicate -> (allowed subject types, allowed object types)
SCHEMA = {
    "Affects": ({"Disease"}, {"Plant"}),
    "Causes": ({"Pest"}, {"Disease"}),
    "Dispersed_by": ({"Disease", "Pest"}, {"Dissemination_pathway"}),
    "Found_on": ({"Pest", "Vector"}, {"Plant", "Dissemination_pathway"}),
    "Located_in": ({"Disease", "Pest", "Plant", "Vector"}, {"Location"}),
    "Occurs_on": ({"Disease", "Pest", "Plant", "Vector"}, {"Date"}),
    "Transmits": ({"Vector"}, {"Disease", "Pest"}),
}
PREDICATES = list(SCHEMA)

# text-bound relation argument roles -> (subject role, object role)
RELATION_ROLES = {
    "Affects": ("Disease", "Plant"),
    "Causes": ("Pest", "Disease"),
    "Dispersed_by": ("Nuisance", "Dissemination_pathway"),
    "Found_on": ("Organism", "Habitat"),
    "Located_in": ("Object", "Location"),
    "Occurs_on": ("Object", "Date"),
    "Transmits": ("Vector", "Nuisance"),
}


@dataclass
class Mention:
    start: int
    end: int
    type: str
    text: str
    score: float = 1.0
    norm_ids: tuple = ()
    id: str = ""


@dataclass
class Document:
    doc_id: str
    text: str
    split: str
    knowledge_graph: list = field(default_factory=list)
    gold_mentions: list = field(default_factory=list)
    gold_relations: list = field(default_factory=list)  # (subject mention id, predicate, object mention id)
    gold_corefs: list = field(default_factory=list)
    _sent_starts: list = field(default_factory=list, repr=False)
    _par_starts: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._par_starts = [0] + [m.end() for m in re.finditer(r"\n+", self.text)]
        cuts = set(self._par_starts)
        for m in re.finditer(r"(?<=[.!?;])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])", self.text):
            prev_word = self.text[: m.start()].rsplit(None, 1)[-1] if self.text[: m.start()].strip() else ""
            if len(prev_word.rstrip(".")) <= 2 and prev_word[:1].isupper():
                continue  # abbreviations like "X. fastidiosa", "Dr."
            cuts.add(m.end())
        self._sent_starts = sorted(cuts)

    def sentence_of(self, offset: int) -> int:
        return bisect.bisect_right(self._sent_starts, offset) - 1

    def paragraph_of(self, offset: int) -> int:
        return bisect.bisect_right(self._par_starts, offset) - 1

    def sentence_span(self, idx: int) -> tuple:
        end = self._sent_starts[idx + 1] if idx + 1 < len(self._sent_starts) else len(self.text)
        return self._sent_starts[idx], end

    @property
    def n_sentences(self) -> int:
        return len(self._sent_starts)


def load_split(split: str) -> list:
    raw = json.loads((DATA_DIR / f"PestCLEF-2026_{split}.json").read_text(encoding="utf-8"))
    docs = []
    for x in raw:
        text = (DATA_DIR / "EPOP_documents" / split / f"{x['doc_id']}.txt").read_text(encoding="utf-8")
        doc = Document(doc_id=x["doc_id"], text=text, split=split, knowledge_graph=x.get("knowledge_graph", []))
        tb = x.get("text_bound_annotations")
        if tb:
            for e in tb["entities"]:
                ids = tuple(f"{n['resource']}:{n['reference']}" for n in e.get("normalizations", []))
                doc.gold_mentions.append(
                    Mention(e["offsets"][0][0], e["offsets"][-1][1], e["type"], e["form"], 1.0, ids, e["id"])
                )
            for r in tb["relations"]:
                s_role, o_role = RELATION_ROLES[r["type"]]
                doc.gold_relations.append((r["args"][s_role], r["type"], r["args"][o_role]))
            doc.gold_corefs = tb["identity_coreferences"]
        docs.append(doc)
    return docs
