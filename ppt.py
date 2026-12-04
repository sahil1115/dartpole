# ppt.py
# Convert to PPT — turns one indexed PDF into a PowerPoint deck: a title
# slide, an agenda, content slides (with native charts wherever the document
# has data), and a key-takeaways slide.
#
# The local model's context window (OLLAMA_NUM_CTX) is far smaller than a
# typical PDF, so the document is read in order as fixed-size sections. Each
# section gets two calls — one writes its slides, one extracts its chartable
# data — and a final call writes the title, agenda, and takeaways from the
# slides produced.
#
# Same rule as bills.py: the model is never trusted with a number. Every
# chart value must match a number that literally appears in the section the
# chart was drawn from, or the chart is dropped; a bullet or title that
# cites a number not found in the source is dropped too. Prose can't be
# checked that way — for that the prompts forbid outside knowledge and the
# model runs at OLLAMA_TEMPERATURE.

import io
import logging
import os
import re

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

import bills
import config
import insights

logger = logging.getLogger(config.APP_NAME + ".PPT")


class PptError(Exception):
    """A failure whose message can be shown to the user as-is."""


# ----------------------------------------------------------------------------
# Reading the document
# ----------------------------------------------------------------------------

def _pieces(paragraph, max_chars):
    """Cuts one oversized paragraph (e.g. a long extracted table) at line or
    word boundaries so no piece exceeds max_chars."""
    while len(paragraph) > max_chars:
        cut = paragraph.rfind("\n", 0, max_chars)
        if cut <= 0:
            cut = paragraph.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        yield paragraph[:cut].strip()
        paragraph = paragraph[cut:].strip()
    if paragraph:
        yield paragraph


def split_sections(text, max_chars):
    """Packs the document's paragraphs, in order, into sections of at most
    max_chars, so each section fits one model call."""
    sections, current = [], ""
    for paragraph in re.split(r"\n\s*\n", text):
        for piece in _pieces(paragraph.strip(), max_chars):
            if current and len(current) + len(piece) + 2 > max_chars:
                sections.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        sections.append(current)
    return sections


# ----------------------------------------------------------------------------
# Number checks — the guard against invented figures
# ----------------------------------------------------------------------------

# A number not glued to a preceding letter/digit, so labels such as "Q1" or
# "FY2024" are not read as figures, and the "-" in "2019-2020" is not read
# as a minus sign.
_NUMBER_RE = re.compile(r"(?<![\w.,])([-−]?)(\d+(?:[.,]\d+)*)")


def _to_number(sign, digits):
    try:
        value = bills._normalize_amount(digits)
    except ValueError:
        return None
    return -value if sign else value


def numbers_in(text):
    """Every number written in text, as signed floats. Source text and model
    output go through the same parser, so "1,200" and "1200" compare equal."""
    found = set()
    for m in _NUMBER_RE.finditer(text or ""):
        value = _to_number(m.group(1), m.group(2))
        if value is not None:
            found.add(value)
    return found


def numbers_ok(text, allowed):
    return numbers_in(text) <= allowed


def parse_value(raw):
    """The number in one chart value string such as "$1,200", "45%", or
    "-3.5", or None if it has none."""
    m = _NUMBER_RE.search(str(raw))
    return _to_number(m.group(1), m.group(2)) if m else None


def _clean_text(value):
    return " ".join(str(value or "").split()).strip(" -•*").rstrip(".")


def clean_bullets(raw_bullets, allowed, limit):
    bullets = []
    for raw in raw_bullets or []:
        text = _clean_text(raw)
        if not text:
            continue
        if not numbers_ok(text, allowed):
            logger.info(f"Dropped bullet citing a number not in the source: {text!r}")
            continue
        bullets.append(text)
        if len(bullets) >= limit:
            break
    return bullets


def clean_chart(raw, allowed):
    """Returns a chart spec whose every value was found in the source text,
    or None. A chart is all-or-nothing: one unverifiable value drops it."""
    if not isinstance(raw, dict) or raw.get("type") not in ("bar", "line", "pie"):
        return None
    kind = raw["type"]
    categories = [_clean_text(c) for c in raw.get("categories") or []]
    raw_series = [s for s in raw.get("series") or [] if isinstance(s, dict)]
    if not (2 <= len(categories) <= config.PPT_MAX_CHART_CATEGORIES) or not all(categories):
        logger.info(f"Dropped chart {raw.get('title')!r}: {len(categories)} categories.")
        return None
    if not raw_series or len(raw_series) > config.PPT_MAX_CHART_SERIES:
        logger.info(f"Dropped chart {raw.get('title')!r}: {len(raw_series)} series.")
        return None

    series, raw_values_all = [], []
    for s in raw_series:
        raw_values = [str(v) for v in s.get("values") or []]
        if len(raw_values) != len(categories):
            logger.info(f"Dropped chart {raw.get('title')!r}: {len(raw_values)} values for {len(categories)} categories.")
            return None
        values = [parse_value(v) for v in raw_values]
        if any(v is None or v not in allowed for v in values):
            logger.info(f"Dropped chart {raw.get('title')!r}: values {raw_values} not all found in the source.")
            return None
        series.append({"name": _clean_text(s.get("name")) or "Value", "values": values})
        raw_values_all += raw_values

    # A pie only reads as parts of a whole with one series of a few positive
    # values; anything else is still valid data, shown as bars instead.
    if kind == "pie" and (len(series) != 1 or len(categories) > config.PPT_MAX_PIE_SLICES
                          or any(v <= 0 for v in series[0]["values"])):
        kind = "bar"

    title = _clean_text(raw.get("title"))
    return {
        "type": kind,
        "title": title if numbers_ok(title, allowed) else "",
        "categories": categories,
        "series": series,
        "percent": all(v.strip().endswith("%") for v in raw_values_all),
    }


def clean_slides(parsed, section_text):
    """Validates the model's slides for one section against that section's
    text. Returns only slides that still have content after the checks."""
    allowed = numbers_in(section_text)
    slides = []
    raw_slides = parsed.get("slides") if isinstance(parsed, dict) else None
    for raw in raw_slides or []:
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title"))
        bullets = clean_bullets(raw.get("bullets"), allowed, config.PPT_MAX_BULLETS)
        if not title or not numbers_ok(title, allowed) or not bullets:
            continue
        slides.append({"title": title, "bullets": bullets, "chart": None})
        if len(slides) >= config.PPT_MAX_SLIDES_PER_SECTION:
            break
    return slides


def clean_charts(parsed, section_text):
    """The verified charts from one section's chart answer, duplicates (same
    values) removed."""
    allowed = numbers_in(section_text)
    charts, seen = [], set()
    raw_charts = parsed.get("charts") if isinstance(parsed, dict) else None
    for raw in raw_charts or []:
        chart = clean_chart(raw, allowed)
        if not chart:
            continue
        key = tuple(v for s in chart["series"] for v in s["values"])
        if key in seen:
            continue
        seen.add(key)
        charts.append(chart)
        if len(charts) >= config.PPT_MAX_CHARTS_PER_SECTION:
            break
    return charts


def _words(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def attach_charts(slides, charts):
    """Puts each chart on the section slide that talks about it most (shared
    figures count double, then shared words). A chart no free slide matches
    gets a slide of its own at the end of the section."""
    for chart in charts:
        chart_numbers = {v for s in chart["series"] for v in s["values"]}
        chart_words = _words(chart["title"] + " " + " ".join(chart["categories"]))
        best, best_score = None, 0
        for slide in slides:
            if slide["chart"]:
                continue
            text = slide["title"] + " " + " ".join(slide["bullets"])
            score = 2 * len(chart_numbers & numbers_in(text)) + len(chart_words & _words(text))
            if score > best_score:
                best, best_score = slide, score
        if best:
            best["chart"] = chart
            best["bullets"] = best["bullets"][: config.PPT_MAX_BULLETS_WITH_CHART]
        else:
            # The chart's title becomes the slide title rather than repeating.
            slides.append({"title": chart["title"] or "Key figures", "bullets": [], "chart": {**chart, "title": ""}})
    return slides


# ----------------------------------------------------------------------------
# Model calls
# ----------------------------------------------------------------------------

_STR = {"type": "string"}
_STR_LIST = {"type": "array", "items": _STR}

_SECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": _STR, "bullets": _STR_LIST},
                "required": ["title", "bullets"],
            },
        },
    },
    "required": ["slides"],
}

_CHART_SCHEMA = {
    "type": "object",
    "properties": {
        "charts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["bar", "line", "pie"]},
                    "title": _STR,
                    "categories": _STR_LIST,
                    "series": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"name": _STR, "values": _STR_LIST},
                            "required": ["name", "values"],
                        },
                    },
                },
                "required": ["type", "title", "categories", "series"],
            },
        },
    },
    "required": ["charts"],
}

_OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {"deck_title": _STR, "subtitle": _STR, "agenda": _STR_LIST, "takeaways": _STR_LIST},
    "required": ["deck_title", "subtitle", "agenda", "takeaways"],
}


def _outline(llm_client, content, document_name, allowed):
    """Title, subtitle, agenda, and takeaways, written from the content
    slides already produced. Every field has a deterministic fallback, so a
    bad answer here degrades the deck instead of failing it."""
    lines, used = [], 0
    for slide in content:
        line = f"- {slide['title']}: " + "; ".join(slide["bullets"][:2])
        if used + len(line) > config.PPT_SECTION_CHARS:
            break
        lines.append(line)
        used += len(line) + 1
    prompt = (config.PPT_OUTLINE_PROMPT
              .replace("{document_name}", document_name)
              .replace("{slides}", "\n".join(lines)))
    parsed = bills._safe_json(insights._invoke_no_think(llm_client, prompt, format_schema=_OUTLINE_SCHEMA))
    parsed = parsed if isinstance(parsed, dict) else {}

    title = _clean_text(parsed.get("deck_title"))
    subtitle = _clean_text(parsed.get("subtitle"))
    agenda = clean_bullets(parsed.get("agenda"), allowed, 6)
    takeaways = clean_bullets(parsed.get("takeaways"), allowed, 5)
    return {
        "title": title if title and numbers_ok(title, allowed) else document_name,
        "subtitle": subtitle if numbers_ok(subtitle, allowed) else "",
        "agenda": agenda if len(agenda) >= 2 else [s["title"] for s in content[:6]],
        "takeaways": takeaways or [s["bullets"][0] for s in content if s["bullets"]][:5],
    }


def generate_deck(llm_client, vector_store, source, progress=None):
    """Reads one indexed PDF and returns (pptx_bytes, info). `progress` is
    called with keyword fields (stage, done, total) as the work advances.
    Raises PptError with a user-facing message for expected failures."""
    progress = progress or (lambda **fields: None)
    document_name = os.path.splitext(os.path.basename(source))[0]

    progress(stage="reading", done=0, total=0)
    text = bills.load_document_text(vector_store, source)
    if len(text.strip()) < config.PPT_MIN_TEXT_CHARS:
        raise PptError(
            "This PDF has little or no readable text. It may be empty, or a scanned image. "
            "Install Tesseract OCR and Poppler (see README), then Re-index to read scanned pages."
        )

    all_sections = split_sections(text, config.PPT_SECTION_CHARS)
    sections = all_sections[: config.PPT_MAX_SECTIONS]
    note = ""
    if len(sections) < len(all_sections):
        covered = sum(len(s) for s in sections) * 100 // max(1, sum(len(s) for s in all_sections))
        note = f"This deck covers the first {covered}% of the document (it is longer than one deck can cover)."
        logger.info(f"'{document_name}': {len(all_sections)} sections, capped at {len(sections)}.")

    content = []
    progress(stage="writing", done=0, total=len(sections))
    for i, section in enumerate(sections):
        prompt = (config.PPT_SECTION_PROMPT
                  .replace("{part}", str(i + 1))
                  .replace("{total}", str(len(sections)))
                  .replace("{document_name}", document_name)
                  .replace("{max_slides}", str(config.PPT_MAX_SLIDES_PER_SECTION))
                  .replace("{section_text}", section))
        # RuntimeError (Ollama unreachable) propagates: later sections would
        # fail the same way. An unusable answer just yields no slides/charts.
        raw = insights._invoke_no_think(llm_client, prompt, format_schema=_SECTION_SCHEMA)
        slides = clean_slides(bills._safe_json(raw), section)
        if not slides:
            logger.warning(f"'{document_name}' section {i + 1}: no usable slides from the model.")
        progress(done=i + 0.5)
        chart_prompt = config.PPT_CHART_PROMPT.replace("{section_text}", section)
        raw = insights._invoke_no_think(llm_client, chart_prompt, format_schema=_CHART_SCHEMA)
        content.extend(attach_charts(slides, clean_charts(bills._safe_json(raw), section)))
        progress(done=i + 1)

    if not content:
        raise PptError(
            f"The model ({llm_client.model}) didn't produce any usable slides from this document. "
            "Try again, or pick a different model."
        )

    progress(stage="outlining")
    outline = _outline(llm_client, content, document_name, numbers_in(text))

    progress(stage="building")
    deck = {**outline, "source_name": os.path.basename(source), "note": note, "slides": content}
    data = build_pptx(deck)
    return data, {"slide_count": len(content) + 3, "note": note}


# ----------------------------------------------------------------------------
# Building the .pptx
# ----------------------------------------------------------------------------

FONT = "Calibri"
DARK_BG = RGBColor(0x1F, 0x2A, 0x44)
TEXT = RGBColor(0x1C, 0x1C, 0x1E)
MUTED = RGBColor(0x5F, 0x63, 0x68)
ON_DARK = RGBColor(0xFF, 0xFF, 0xFF)
ON_DARK_MUTED = RGBColor(0xC3, 0xCC, 0xDD)
GRID = RGBColor(0xE3, 0xE3, 0xE6)
ACCENT = RGBColor(0x25, 0x7D, 0xE0)
# Colorblind-safe categorical order (validated on a white background) —
# assigned in fixed order, never cycled.
SERIES_COLORS = [RGBColor.from_string(h) for h in
                 ("257DE0", "F47230", "00B894", "F2A600", "EE7FAC", "008A17", "6A4CE2", "EC4647")]

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.6)
CONTENT_W = SLIDE_W - 2 * MARGIN
BODY_TOP = Inches(1.6)
BODY_H = Inches(5.25)


def _text_box(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def _run(paragraph, text, size, color, bold=False):
    run = paragraph.add_run()
    run.text = text
    _style_run(run, size, color, bold)


def _style_run(run, size, color, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def _write(tf, text, size, color, bold=False, align=PP_ALIGN.LEFT):
    p = tf.paragraphs[0]
    p.alignment = align
    _run(p, text, size, color, bold)


def _background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _bulletize(paragraph, color):
    """Real PowerPoint bullets (a:buChar), not a literal bullet character."""
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(0.32))))
    pPr.set("indent", str(-Emu(Inches(0.32))))
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", str(color))
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def _bullets(slide, bullets, x, y, w, h, size, color=TEXT, bullet_color=ACCENT):
    tf = _text_box(slide, x, y, w, h)
    tf.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE  # safety net for an unusually long bullet
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(size * 0.75)  # set before the bullet elements: a:pPr child order matters
        p.line_spacing = 1.1
        _bulletize(p, bullet_color)
        _run(p, text, size, color)


def _bullet_size(bullets, narrow):
    chars = sum(len(b) for b in bullets)
    if narrow:
        return 18 if chars <= 260 else 16
    return 20 if chars <= 480 else 18


def _title(slide, text, color=TEXT):
    tf = _text_box(slide, MARGIN, Inches(0.45), CONTENT_W, Inches(0.95), anchor=MSO_ANCHOR.MIDDLE)
    _write(tf, text, 32 if len(text) <= 55 else 26, color, bold=True)


def _slide_number(slide, n):
    tf = _text_box(slide, SLIDE_W - MARGIN - Inches(1), Inches(7.0), Inches(1), Inches(0.3))
    _write(tf, str(n), 11, MUTED, align=PP_ALIGN.RIGHT)


def _numbered_rows(slide, items, top, row_h, text_size, text_color, circle_color):
    """The deck's one visual motif: numbered accent circles beside short
    items (agenda and takeaways)."""
    d = Inches(0.52)
    for i, item in enumerate(items):
        y = top + i * row_h
        circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, MARGIN, y + (row_h - d) // 2 - Inches(0.05), d, d)
        circle.fill.solid()
        circle.fill.fore_color.rgb = circle_color
        circle.line.fill.background()
        circle.shadow.inherit = False
        ctf = circle.text_frame
        ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
        ctf.vertical_anchor = MSO_ANCHOR.MIDDLE
        _write(ctf, str(i + 1), 16, ON_DARK, bold=True, align=PP_ALIGN.CENTER)

        tf = _text_box(slide, MARGIN + Inches(0.85), y, CONTENT_W - Inches(0.85), row_h - Inches(0.1),
                       anchor=MSO_ANCHOR.MIDDLE)
        _write(tf, item, text_size, text_color)


def _add_chart(slide, spec, x, y, w, h):
    kind = spec["type"]
    data = CategoryChartData()
    data.categories = spec["categories"]
    for s in spec["series"]:
        data.add_series(s["name"], s["values"])
    chart_type = {"bar": XL_CHART_TYPE.COLUMN_CLUSTERED, "line": XL_CHART_TYPE.LINE_MARKERS,
                  "pie": XL_CHART_TYPE.PIE}[kind]
    chart = slide.shapes.add_chart(chart_type, x, y, w, h, data).chart
    values = [v for s in spec["series"] for v in s["values"]]
    number_format = "#,##0" if all(float(v).is_integer() for v in values) else "General"
    if spec["percent"]:
        number_format += '"%"'

    chart.font.name = FONT
    chart.font.size = Pt(12)
    chart.font.color.rgb = MUTED
    chart.has_title = bool(spec["title"])
    if spec["title"]:
        chart.chart_title.text_frame.text = spec["title"]
        _style_run(chart.chart_title.text_frame.paragraphs[0].runs[0], 14, TEXT, bold=True)

    multi = len(spec["series"]) > 1
    chart.has_legend = multi  # a pie names its slices with labels instead
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)

    plot = chart.plots[0]
    point_count = len(spec["categories"]) * len(spec["series"])
    if kind == "pie":
        for i, point in enumerate(plot.series[0].points):
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = SERIES_COLORS[i]
            point.format.line.color.rgb = ON_DARK  # surface gap between slices
        show_labels, label_pos = True, XL_LABEL_POSITION.OUTSIDE_END
    else:
        for i, series in enumerate(plot.series):
            color = SERIES_COLORS[i]
            if kind == "bar":
                series.format.fill.solid()
                series.format.fill.fore_color.rgb = color
            else:
                series.format.line.color.rgb = color
                series.format.line.width = Pt(2.25)
                series.smooth = False
                series.marker.style = XL_MARKER_STYLE.CIRCLE
                series.marker.size = 8
                series.marker.format.fill.solid()
                series.marker.format.fill.fore_color.rgb = color
                series.marker.format.line.color.rgb = color
        if kind == "bar":
            plot.gap_width = 70
            if multi:
                plot.overlap = -8
        # Selective labels: on every point only while that stays readable.
        show_labels = point_count <= (16 if kind == "bar" else 8)
        label_pos = XL_LABEL_POSITION.OUTSIDE_END if kind == "bar" else XL_LABEL_POSITION.ABOVE

        va = chart.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = GRID
        va.format.line.fill.background()
        va.tick_labels.number_format = number_format
        va.tick_labels.number_format_is_linked = False
        chart.category_axis.format.line.color.rgb = GRID

    if show_labels:
        plot.has_data_labels = True
        labels = plot.data_labels
        labels.font.size = Pt(12)
        labels.font.color.rgb = TEXT
        labels.number_format = number_format
        labels.number_format_is_linked = False
        labels.position = label_pos
        if kind == "pie":
            labels.show_category_name = True


def build_pptx(deck):
    """Renders the deck dict (title, subtitle, source_name, note, agenda,
    slides, takeaways) to .pptx bytes, 16:9, on the blank layout so every
    slide's geometry is set here and consistent."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    blank = prs.slide_layouts[6]

    # Title slide
    s = prs.slides.add_slide(blank)
    _background(s, DARK_BG)
    tf = _text_box(s, MARGIN, Inches(1.9), CONTENT_W, Inches(2.2), anchor=MSO_ANCHOR.BOTTOM)
    _write(tf, deck["title"], 40 if len(deck["title"]) <= 60 else 32, ON_DARK, bold=True)
    if deck["subtitle"]:
        tf = _text_box(s, MARGIN, Inches(4.3), CONTENT_W, Inches(1.0))
        _write(tf, deck["subtitle"], 20, ON_DARK_MUTED)
    tf = _text_box(s, MARGIN, Inches(6.3), CONTENT_W, Inches(0.7), anchor=MSO_ANCHOR.BOTTOM)
    _write(tf, f"Source: {deck['source_name']}", 12, ON_DARK_MUTED)
    if deck["note"]:
        _run(tf.add_paragraph(), deck["note"], 12, ON_DARK_MUTED)

    n = 2
    # Agenda
    s = prs.slides.add_slide(blank)
    _title(s, "Agenda")
    _numbered_rows(s, deck["agenda"], BODY_TOP + Inches(0.1), Inches(0.82), 22, TEXT, ACCENT)
    _slide_number(s, n)

    # Content
    for slide in deck["slides"]:
        n += 1
        s = prs.slides.add_slide(blank)
        _title(s, slide["title"])
        chart, bullets = slide["chart"], slide["bullets"]
        if chart and bullets:
            left_w = Inches(4.7)
            _bullets(s, bullets, MARGIN, BODY_TOP + Inches(0.15), left_w, BODY_H - Inches(0.15),
                     _bullet_size(bullets, narrow=True))
            gap = Inches(0.4)
            _add_chart(s, chart, MARGIN + left_w + gap, BODY_TOP, CONTENT_W - left_w - gap, BODY_H)
        elif chart:
            _add_chart(s, chart, MARGIN, BODY_TOP, CONTENT_W, BODY_H)
        else:
            _bullets(s, bullets, MARGIN, BODY_TOP + Inches(0.15), Inches(11), BODY_H - Inches(0.15),
                     _bullet_size(bullets, narrow=False))
        _slide_number(s, n)

    # Closing: key takeaways
    s = prs.slides.add_slide(blank)
    _background(s, DARK_BG)
    _title(s, "Key Takeaways", ON_DARK)
    _numbered_rows(s, deck["takeaways"], BODY_TOP + Inches(0.1), Inches(0.95), 20, ON_DARK, ACCENT)

    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()
