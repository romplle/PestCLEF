"""Build docs/презентация.pptx from docs/презентация.md, speaker notes from docs/речь.md.

  python scripts/build_slides.py
"""

import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

FONT = "Segoe UI"
INK = RGBColor(0x1F, 0x24, 0x2B)
MUTED = RGBColor(0x6B, 0x72, 0x80)
ACCENT = RGBColor(0x2E, 0x6B, 0x3F)
PALE = RGBColor(0xEE, 0xF3, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TYPE_COLORS = {
    "Pest": RGBColor(0xB5, 0x3A, 0x2E),
    "Plant": RGBColor(0x2E, 0x6B, 0x3F),
    "Location": RGBColor(0x2F, 0x5D, 0x8A),
    "Date": RGBColor(0x6B, 0x4C, 0x9A),
    "Disease": RGBColor(0xC8, 0x86, 0x2A),
}
OBJECT_TYPE = {"Found_on": "Plant", "Affects": "Plant", "Located_in": "Location", "Occurs_on": "Date"}

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.7)
BODY_TOP = Inches(1.55)

PIPELINE_TITLE = "Откуда берётся решение"
PIPELINE = {
    "row": ["Новый текст", "Имена из словаря", "Пары: бустинг, порог 0.40", "Граф документа"],
    "memory": "Обучающие графы: 110 + 55 документов",
    "neighbor": "Ближайший документ, сходство ≥ 0.35",
    "memory_to": {1: "формы имён", 2: "счётчики пар"},
}


# ---------------------------------------------------------------- markdown


def parse_slides(text: str) -> list:
    slides = []
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        number, _, title = head.partition(". ")
        blocks, gap = [], False
        for line in body.splitlines():
            line = line.strip().replace("`", "")
            if not line or line == "---":
                gap = bool(blocks)
                continue
            if line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells):
                    continue
                if blocks and blocks[-1][0] == "table":
                    blocks[-1][1].append(cells)
                else:
                    blocks.append(("table", [cells], gap))
            elif line.startswith("- "):
                blocks.append(("bullet", line[2:], gap))
            else:
                blocks.append(("text", line, gap))
            gap = False
        slides.append({"number": int(number), "title": title.strip(), "blocks": blocks})
    return slides


def parse_notes(text: str) -> tuple:
    main, _, questions = text.partition("\n# Если спросят")
    notes = {}
    for chunk in re.split(r"^## Слайд ", main, flags=re.M)[1:]:
        head, _, body = chunk.partition("\n")
        notes[int(head.strip())] = body.replace("---", "").strip()
    return notes, questions.replace("**", "").strip()


# ---------------------------------------------------------------- drawing helpers


def add_run(paragraph, text, size, bold=False, color=INK, font=FONT):
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return run


def set_bullet(paragraph):
    props = paragraph._p.get_or_add_pPr()
    props.set("marL", str(Emu(Inches(0.32))))
    props.set("indent", str(-Emu(Inches(0.32))))
    props.append(props.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    props.append(props.makeelement(qn("a:buChar"), {"char": "•"}))


def text_box(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = 0
    return frame


def body_size(blocks) -> int:
    chars = sum(len(v) for kind, v, _ in blocks if kind != "table")
    return 22 if chars < 500 else 20 if chars < 800 else 18


def add_blocks(slide, x, y, w, h, blocks, size=None):
    size = size or body_size(blocks)
    frame = text_box(slide, x, y, w, h)
    first = True
    for kind, value, gap in blocks:
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        paragraph.space_after = Pt(6)
        if gap and not first:
            paragraph.space_before = Pt(10)
        first = False
        if kind == "bullet":
            set_bullet(paragraph)
            head, sep, tail = value.partition(" — ")
            if sep and len(head) <= 14 and " " not in head:
                add_run(paragraph, head, size, bold=True, color=ACCENT)
                add_run(paragraph, " — " + tail, size)
                continue
        add_run(paragraph, value, size)
    return frame


def rounded(slide, x, y, w, h, text, fill, color=WHITE, size=16, bold=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    frame = shape.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    add_run(paragraph, text, size, bold=bold, color=color)
    return shape


def right_of(shape):
    return shape.left + shape.width, shape.top + shape.height // 2


def left_of(shape):
    return shape.left, shape.top + shape.height // 2


def top_of(shape, x=None):
    return (shape.left + shape.width // 2 if x is None else x), shape.top


def bottom_of(shape, x=None):
    return (shape.left + shape.width // 2 if x is None else x), shape.top + shape.height


def arrow(slide, start, end, color=MUTED):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, int(start[0]), int(start[1]), int(end[0]), int(end[1]))
    line.line.color.rgb = color
    line.line.width = Pt(2)
    ln = line.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return line


def label(slide, cx, cy, text, size=14, color=ACCENT, width=Inches(1.9), font="Consolas"):
    height = Inches(0.4)
    box = slide.shapes.add_textbox(int(cx - width / 2), int(cy - height / 2), width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    frame = box.text_frame
    frame.margin_left = frame.margin_right = Inches(0.05)
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.alignment = PP_ALIGN.CENTER
    add_run(paragraph, text, size, bold=True, color=color, font=font)


def bar_chart(slide, x, y, w, h, categories, values, digits, title, label_w, size=16):
    """Horizontal bars drawn as plain shapes, so every viewer shows them."""
    caption = text_box(slide, x, y, w, Inches(0.45))
    add_run(caption.paragraphs[0], title, 14, bold=True, color=MUTED)
    top = y + Inches(0.55)
    row_h = (h - Inches(0.55)) / len(values)
    bar_x = x + label_w + Inches(0.2)
    value_w = Inches(0.9)
    full = w - label_w - Inches(0.2) - value_w
    peak = max(values) or 1
    for i, (name, value) in enumerate(zip(categories, values)):
        row_y = int(top + i * row_h)
        frame = text_box(slide, x, row_y, label_w, int(row_h), MSO_ANCHOR.MIDDLE)
        frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
        add_run(frame.paragraphs[0], name, size)
        bar_w = int(full * value / peak)
        if bar_w > 0:
            bar_h = int(row_h * 0.62)
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, bar_x, int(row_y + (row_h - bar_h) / 2), bar_w, bar_h)
            bar.fill.solid()
            bar.fill.fore_color.rgb = ACCENT
            bar.line.fill.background()
            bar.shadow.inherit = False
        frame = text_box(slide, bar_x + bar_w + Inches(0.12), row_y, value_w, int(row_h), MSO_ANCHOR.MIDDLE)
        add_run(frame.paragraphs[0], f"{value:.{digits}f}", size, bold=True)


# ---------------------------------------------------------------- visuals


def graph_edges(blocks):
    edges = []
    for kind, value, _ in blocks:
        parts = value.split(" — ") if kind == "bullet" else []
        if len(parts) == 3:
            edges.append(parts)
    return edges


def draw_graph(slide, x, y, w, h, edges):
    node_h = Inches(0.75)
    subject_w, object_w = Inches(2.0), Inches(2.6)
    subject = rounded(slide, x, int(y + (h - node_h) / 2), subject_w, node_h, edges[0][0], TYPE_COLORS["Pest"], size=18)
    for i, (_, predicate, obj) in enumerate(edges):
        oy = int(y + (h - node_h) * i / max(len(edges) - 1, 1))
        color = TYPE_COLORS.get(OBJECT_TYPE.get(predicate), ACCENT)
        target = rounded(slide, x + w - object_w, oy, object_w, node_h, obj, color, size=18)
        arrow(slide, right_of(subject), left_of(target))
        cx = (x + subject_w + x + w - object_w) / 2
        cy = (y + h / 2 + oy + node_h / 2) / 2
        label(slide, cx, cy, predicate)


def draw_pipeline(slide, top):
    row = PIPELINE["row"]
    gap = Inches(0.55)
    box_w = int((W - 2 * MARGIN - gap * (len(row) - 1)) / len(row))
    box_h = Inches(0.85)
    boxes = []
    for i, text in enumerate(row):
        fill = ACCENT if i == len(row) - 1 else PALE
        color = WHITE if i == len(row) - 1 else INK
        boxes.append(rounded(slide, MARGIN + i * (box_w + gap), top, box_w, box_h, text, fill, color, size=17))
    for a, b in zip(boxes, boxes[1:]):
        arrow(slide, right_of(a), left_of(b))

    low = top + box_h + Inches(1.0)
    memory = rounded(slide, MARGIN + box_w + gap, low, box_w * 2 + gap, box_h, PIPELINE["memory"], INK, size=17)
    for i, text in PIPELINE["memory_to"].items():
        target = boxes[i]
        cx = target.left + target.width // 2
        arrow(slide, top_of(memory, cx), bottom_of(target), color=ACCENT)
        label(slide, cx, (target.top + target.height + memory.top) / 2, text, size=13, width=Inches(1.8), font=FONT)
    neighbor = rounded(slide, boxes[-1].left, low, box_w, box_h, PIPELINE["neighbor"], PALE, INK, size=14)
    arrow(slide, right_of(memory), left_of(neighbor), color=ACCENT)
    arrow(slide, top_of(neighbor), bottom_of(boxes[-1]), color=ACCENT)
    label(slide, neighbor.left + neighbor.width // 2, (boxes[-1].top + boxes[-1].height + neighbor.top) / 2,
          "рёбра соседа", size=13, width=Inches(1.8), font=FONT)


def value_cards(blocks):
    cards = []
    for kind, value, _ in blocks:
        match = re.fullmatch(r"(.+) — (около )?([\d.]+)", value) if kind == "bullet" else None
        if not match:
            return []
        cards.append((match.group(1), ("≈ " if match.group(2) else "") + match.group(3)))
    return cards


def draw_cards(slide, top, cards):
    gap = Inches(0.4)
    card_w = int((W - 2 * MARGIN - gap * (len(cards) - 1)) / len(cards))
    for i, (caption, number) in enumerate(cards):
        x = MARGIN + i * (card_w + gap)
        last = i == len(cards) - 1
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, top, card_w, Inches(1.9))
        shape.fill.solid()
        shape.fill.fore_color.rgb = ACCENT if last else PALE
        shape.line.fill.background()
        shape.shadow.inherit = False
        frame = shape.text_frame
        frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        add_run(p, number, 44, bold=True, color=WHITE if last else ACCENT)
        p = frame.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        add_run(p, caption, 16, color=WHITE if last else INK)


def counts_in(value):
    pairs = re.findall(r"([A-Z][A-Za-z_]+) (\d+)", value)
    return [(name, int(n)) for name, n in pairs] if len(pairs) >= 5 else []


# ---------------------------------------------------------------- slides


def chrome(slide, number, total, title):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN, Inches(0.55), Inches(0.12), Inches(0.6))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    frame = text_box(slide, MARGIN + Inches(0.3), Inches(0.42), W - 2 * MARGIN, Inches(0.85), MSO_ANCHOR.MIDDLE)
    add_run(frame.paragraphs[0], title, 30, bold=True)
    frame = text_box(slide, W - MARGIN - Inches(1.5), H - Inches(0.55), Inches(1.5), Inches(0.35))
    frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    add_run(frame.paragraphs[0], f"{number} / {total}", 12, color=MUTED)


def title_slide(slide, spec):
    lines = [v for kind, v, _ in spec["blocks"] if kind == "text"]
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.35), H)
    band.fill.solid()
    band.fill.fore_color.rgb = ACCENT
    band.line.fill.background()
    frame = text_box(slide, Inches(1.2), Inches(2.2), Inches(11), Inches(1.3), MSO_ANCHOR.BOTTOM)
    add_run(frame.paragraphs[0], lines[0], 54, bold=True)
    frame = text_box(slide, Inches(1.2), Inches(3.6), Inches(11), Inches(1.0))
    add_run(frame.paragraphs[0], lines[1], 28, color=ACCENT)
    frame = text_box(slide, Inches(1.2), Inches(5.5), Inches(11), Inches(0.6))
    add_run(frame.paragraphs[0], " ".join(lines[2:]), 22, color=INK)


def final_slide(slide, spec):
    text = " ".join(v for kind, v, _ in spec["blocks"] if kind == "text") or spec["title"]
    frame = text_box(slide, MARGIN, Inches(2.8), W - 2 * MARGIN, Inches(1.4), MSO_ANCHOR.MIDDLE)
    frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    add_run(frame.paragraphs[0], text, 44, bold=True, color=ACCENT)


def content_slide(slide, spec):
    blocks = spec["blocks"]
    width = W - 2 * MARGIN
    bottom = H - Inches(0.8)
    tables = [b for b in blocks if b[0] == "table"]
    edges = graph_edges(blocks)
    cards = value_cards([b for b in blocks if b[0] == "bullet"])
    counts = next((counts_in(v) for kind, v, _ in blocks if kind == "text" and counts_in(v)), [])

    if edges:
        rest = [b for b in blocks if not (b[0] == "bullet" and len(b[1].split(" — ")) == 3)]
        add_blocks(slide, MARGIN, BODY_TOP, Inches(5.0), bottom - BODY_TOP, rest)
        draw_graph(slide, MARGIN + Inches(5.6), BODY_TOP + Inches(0.3), width - Inches(5.6), Inches(4.6), edges)
    elif spec["title"] == PIPELINE_TITLE:
        add_blocks(slide, MARGIN, BODY_TOP, width, Inches(2.3), blocks, size=18)
        draw_pipeline(slide, BODY_TOP + Inches(2.55))
    elif cards:
        before = blocks[: next(i for i, b in enumerate(blocks) if b[0] == "bullet")]
        after = [b for b in blocks if b not in before and b[0] != "bullet"]
        add_blocks(slide, MARGIN, BODY_TOP, width, Inches(1.4), before, size=20)
        draw_cards(slide, BODY_TOP + Inches(1.5), cards)
        add_blocks(slide, MARGIN, BODY_TOP + Inches(3.7), width, Inches(1.5), after, size=18)
    elif tables:
        rows = tables[0][1]
        header, rows = rows[0], rows[1:]
        categories = [r[0] + (f"  ({r[2]})" if len(r) > 2 else "") for r in rows]
        values = [float(r[1]) for r in rows]
        text = [b for b in blocks if b[0] != "table"]
        caption = header[1] + (f", в скобках — {header[2].lower()}" if len(header) > 2 else "")
        if len(rows) > 10:
            bar_chart(slide, MARGIN, BODY_TOP, Inches(7.6), bottom - BODY_TOP, categories, values, 2, caption, Inches(3.2), size=13)
            add_blocks(slide, MARGIN + Inches(7.9), BODY_TOP + Inches(0.2), width - Inches(7.9), bottom - BODY_TOP, text, size=15)
        elif len(rows) > 4:
            bar_chart(slide, MARGIN, BODY_TOP, Inches(6.4), bottom - BODY_TOP, categories, values, 2, caption, Inches(2.5))
            add_blocks(slide, MARGIN + Inches(6.8), BODY_TOP + Inches(0.2), width - Inches(6.8), bottom - BODY_TOP, text, size=16)
        else:
            bar_chart(slide, MARGIN, BODY_TOP, width, Inches(3.1), categories, values, 3, caption, Inches(6.4), size=18)
            add_blocks(slide, MARGIN, BODY_TOP + Inches(3.3), width, bottom - BODY_TOP - Inches(3.3), text, size=18)
    elif counts:
        text = [b for b in blocks if not counts_in(b[1])]
        add_blocks(slide, MARGIN, BODY_TOP, Inches(6.0), bottom - BODY_TOP, text)
        bar_chart(
            slide, MARGIN + Inches(6.5), BODY_TOP, width - Inches(6.5), bottom - BODY_TOP,
            [n for n, _ in counts], [v for _, v in counts], 0, "Рёбер в файле", Inches(1.9),
        )
    else:
        add_blocks(slide, MARGIN, BODY_TOP, width, bottom - BODY_TOP, blocks)


def main():
    specs = parse_slides((DOCS / "презентация.md").read_text(encoding="utf-8"))
    notes, questions = parse_notes((DOCS / "речь.md").read_text(encoding="utf-8"))
    deck = Presentation()
    deck.slide_width, deck.slide_height = W, H
    blank = deck.slide_layouts[6]
    total = len(specs)
    for i, spec in enumerate(specs):
        slide = deck.slides.add_slide(blank)
        if i == 0:
            title_slide(slide, spec)
        elif i == total - 1:
            final_slide(slide, spec)
        else:
            chrome(slide, spec["number"], total, spec["title"])
            content_slide(slide, spec)
        note = notes.get(spec["number"], "")
        if i == total - 1 and questions:
            note = f"{note}\n\nЕсли спросят\n\n{questions}".strip()
        slide.notes_slide.notes_text_frame.text = note
    out = DOCS / "презентация.pptx"
    deck.save(out)
    print(f"wrote {out}: {total} slides")


if __name__ == "__main__":
    main()
