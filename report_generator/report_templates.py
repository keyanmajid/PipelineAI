"""
PipelineAI report design system.

Visual language: editorial "digital magazine" report -- royal blue cover with
layered diagonal planes and a molecular node motif, pale-blue key-takeaway
circles, ring gauges, big-number stat blocks, numbered section headers and a
solid blue "Why this matters" call-out.

Everything is drawn with ReportLab primitives (built-in Helvetica only, no
external font or image files needed).
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


# ---------------------------------------------------------
# PALETTE
# ---------------------------------------------------------

BLUE = colors.HexColor("#3D6AD6")          # royal blue (cover, accents)
DEEP_BLUE = colors.HexColor("#2748A8")     # headings, call-outs
NAVY = colors.HexColor("#14224A")          # strong text
SKY = colors.HexColor("#8EAEF0")           # secondary bars / highlights
PALE = colors.HexColor("#E6EDFB")          # circles, header rows
PALER = colors.HexColor("#F3F6FD")         # panels

# Names used by the previous version, kept so imports keep working.
PRIMARY_COLOR = BLUE
ACCENT_COLOR = SKY
LIGHT_BLUE = PALE
DARK_TEXT = colors.HexColor("#1F2A44")
MUTED_TEXT = colors.HexColor("#6B7794")
BORDER_COLOR = colors.HexColor("#D6DEEF")
WARNING_BG = colors.HexColor("#FFF4DF")
WARNING_TEXT = colors.HexColor("#8A5700")
WHITE = colors.white

VERDICT_HEX = {
    "WITHIN": "#2E9E6B",
    "BORDERLINE": "#D98E04",
    "EXCEEDS": "#D64545",
    "UNKNOWN": "#7A869A",
}

# ---------------------------------------------------------
# PAGE GEOMETRY
# ---------------------------------------------------------

PAGE_W, PAGE_H = A4
PAGE_MARGIN = 18 * mm
CONTENT_W = PAGE_W - 2 * PAGE_MARGIN
HEADER_HEIGHT = 22 * mm
BODY_TOP = 23 * mm
BODY_BOTTOM = 21 * mm


# ---------------------------------------------------------
# TEXT HELPERS
# ---------------------------------------------------------

def fit_text(text, font, size, max_width):
    """Shorten text with '...' so it fits on one line."""
    text = str(text)
    if stringWidth(text, font, size) <= max_width:
        return text
    while text and stringWidth(text + "...", font, size) > max_width:
        text = text[:-1]
    return text + "..."


def wrap_text(text, font, size, max_width, max_lines=3):
    """Greedy word-wrap for canvas-drawn text."""
    words = str(text).split()
    lines, current = [], ""

    for word in words:
        trial = f"{current} {word}".strip()
        if not current or stringWidth(trial, font, size) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word

    if current:
        lines.append(current)

    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = fit_text(lines[-1] + " ...", font, size, max_width)

    return lines or [""]


# ---------------------------------------------------------
# STYLES
# ---------------------------------------------------------

def get_report_styles():
    styles = getSampleStyleSheet()

    def add(name, parent="Normal", **kw):
        styles.add(ParagraphStyle(name=name, parent=styles[parent], **kw))

    add("ReportTitle", fontName="Helvetica-Bold", fontSize=24, leading=28,
        textColor=DEEP_BLUE, alignment=TA_LEFT, spaceAfter=6)
    add("ReportSubtitle", fontName="Helvetica", fontSize=10, leading=14,
        textColor=MUTED_TEXT, alignment=TA_LEFT, spaceAfter=10)
    add("ContentsTitle", fontName="Helvetica-Bold", fontSize=22, leading=26,
        textColor=DEEP_BLUE, spaceAfter=8)
    add("TOCLevel0", fontName="Helvetica", fontSize=10, leading=22,
        textColor=DARK_TEXT, leftIndent=0, firstLineIndent=0)
    add("Lead", fontName="Helvetica", fontSize=10.5, leading=16.5,
        textColor=DARK_TEXT, spaceAfter=12)
    add("SectionHeading", fontName="Helvetica-Bold", fontSize=13, leading=17,
        textColor=DEEP_BLUE, spaceBefore=10, spaceAfter=6, keepWithNext=True)
    add("BodyTextCustom", fontName="Helvetica", fontSize=9, leading=14,
        textColor=DARK_TEXT, spaceAfter=5)
    add("SmallText", fontName="Helvetica", fontSize=7.5, leading=10.5,
        textColor=MUTED_TEXT)
    add("Caption", fontName="Helvetica", fontSize=7.5, leading=10,
        textColor=MUTED_TEXT, alignment=TA_LEFT)
    add("Label", fontName="Helvetica-Bold", fontSize=6.8, leading=9,
        textColor=BLUE, spaceAfter=1.5)
    add("Value", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5,
        textColor=NAVY)
    add("WarningText", fontName="Helvetica-Bold", fontSize=8, leading=12,
        textColor=WARNING_TEXT)
    add("TableHeader", fontName="Helvetica-Bold", fontSize=7, leading=9,
        textColor=DEEP_BLUE)
    add("TableCell", fontName="Helvetica", fontSize=7.8, leading=10.5,
        textColor=DARK_TEXT)
    add("TableCellBold", fontName="Helvetica-Bold", fontSize=7.8, leading=10.5,
        textColor=NAVY)
    add("NumberCell", fontName="Helvetica-Bold", fontSize=9, leading=13,
        textColor=BLUE)
    add("BigNumber", fontName="Helvetica-Bold", fontSize=27, leading=31,
        textColor=BLUE)
    add("BigCaption", fontName="Helvetica", fontSize=7.8, leading=10.5,
        textColor=MUTED_TEXT)
    add("CalloutTitle", fontName="Helvetica-Bold", fontSize=10.5, leading=14,
        textColor=WHITE)
    add("CalloutText", fontName="Helvetica", fontSize=8.5, leading=13,
        textColor=colors.HexColor("#E8EEFF"))
    add("PanelText", fontName="Helvetica", fontSize=8, leading=12.5,
        textColor=DARK_TEXT)

    return styles


# ---------------------------------------------------------
# DECORATIVE DRAWING (canvas level)
# ---------------------------------------------------------

_NODES = [
    (0.00, 0.00, 1.00), (1.55, 0.55, 0.62), (-1.50, 0.70, 0.50),
    (0.55, -1.35, 0.72), (-0.90, -1.20, 0.44), (2.70, -0.10, 0.38),
    (-2.60, -0.20, 0.55), (-0.20, 1.90, 0.42), (1.90, -1.50, 0.34),
]
_EDGES = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (2, 6), (0, 7), (1, 8), (3, 8)]


def draw_node_cluster(c, cx, cy, unit, alpha=1.0):
    """Glassy molecule-style node network (echoes the reference imagery)."""
    c.saveState()
    c.setLineCap(1)
    c.setStrokeColor(WHITE)
    c.setLineWidth(max(0.8, unit * 0.07))
    c.setStrokeAlpha(0.55 * alpha)

    for a, b in _EDGES:
        ax, ay, _ = _NODES[a]
        bx, by, _ = _NODES[b]
        c.line(cx + ax * unit, cy + ay * unit, cx + bx * unit, cy + by * unit)

    for x, y, r in _NODES:
        px, py, pr = cx + x * unit, cy + y * unit, r * unit * 0.62
        c.setFillColor(WHITE)
        c.setFillAlpha(0.20 * alpha)
        c.setStrokeAlpha(0.85 * alpha)
        c.setLineWidth(1)
        c.circle(px, py, pr, stroke=1, fill=1)
        c.setFillAlpha(0.90 * alpha)
        c.circle(px - pr * 0.32, py + pr * 0.34, pr * 0.20, stroke=0, fill=1)

    c.setFillAlpha(1)
    c.setStrokeAlpha(1)
    c.restoreState()


def draw_logo_mark(c, x, y, s, color):
    """Tiny three-node mark used as the PipelineAI logo."""
    nodes = [(0.5, 0.5, 0.40), (1.65, 1.05, 0.28), (1.70, -0.05, 0.22)]
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(max(0.7, s * 0.14))
    c.line(x + nodes[0][0] * s, y + nodes[0][1] * s,
           x + nodes[1][0] * s, y + nodes[1][1] * s)
    c.line(x + nodes[0][0] * s, y + nodes[0][1] * s,
           x + nodes[2][0] * s, y + nodes[2][1] * s)
    for nx, ny, nr in nodes:
        c.circle(x + nx * s, y + ny * s, nr * s, stroke=0, fill=1)
    c.restoreState()


def _polygon(c, points, color, alpha):
    c.setFillColor(color)
    c.setFillAlpha(alpha)
    path = c.beginPath()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    path.close()
    c.drawPath(path, stroke=0, fill=1)
    c.setFillAlpha(1)


def draw_cover(c, doc):
    W, H = PAGE_W, PAGE_H
    info = getattr(doc, "cover_info", None) or {}

    c.saveState()

    # Base + layered diagonal planes
    c.setFillColor(BLUE)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    _polygon(c, [(W * 0.18, H), (W, H), (W, H * 0.52)], WHITE, 0.10)
    _polygon(c, [(W * 0.46, H), (W, H), (W, H * 0.74)], WHITE, 0.12)
    _polygon(c, [(0, 0), (W * 0.62, 0), (0, H * 0.34)], DEEP_BLUE, 0.45)
    _polygon(c, [(0, 0), (W * 0.30, 0), (0, H * 0.16)], NAVY, 0.25)

    draw_node_cluster(c, W * 0.70, H * 0.79, 15 * mm)

    # Logo
    draw_logo_mark(c, PAGE_MARGIN, H - 26 * mm, 3.6 * mm, WHITE)
    c.setFillColor(WHITE)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(PAGE_MARGIN + 10 * mm, H - 24.6 * mm, "PipelineAI")

    # Title block
    y = H * 0.46
    c.setFillColor(WHITE)
    c.setFillAlpha(0.9)
    c.rect(PAGE_MARGIN, y + 52 * mm, 16 * mm, 1.3 * mm, stroke=0, fill=1)
    c.setFillAlpha(0.85)
    c.setFont("Helvetica", 8)
    c.drawString(PAGE_MARGIN, y + 46 * mm,
                 "RADIOGRAPHIC WELD INSPECTION  |  AI-ASSISTED DRAFT")
    c.setFillAlpha(1)

    c.setFont("Helvetica-Bold", 37)
    y += 30 * mm
    for line in ("Weld Defect", "Classification", "Report"):
        c.drawString(PAGE_MARGIN, y, line)
        y -= 14.5 * mm

    c.setFillAlpha(0.88)
    c.setFont("Helvetica", 12)
    c.drawString(PAGE_MARGIN, y + 2 * mm, "AI-Assisted Radiographic Inspection")
    c.setFillAlpha(1)

    # Status pill
    pill_text = "PENDING ENGINEER VERIFICATION"
    pill_w = stringWidth(pill_text, "Helvetica-Bold", 7.5) + 12 * mm
    pill_y = y - 14 * mm
    c.setStrokeColor(WHITE)
    c.setLineWidth(0.9)
    c.setFillColor(WHITE)
    c.setFillAlpha(0.12)
    c.roundRect(PAGE_MARGIN, pill_y, pill_w, 8 * mm, 4 * mm, stroke=1, fill=1)
    c.setFillAlpha(1)
    c.setFont("Helvetica-Bold", 7.5)
    c.drawString(PAGE_MARGIN + 6 * mm, pill_y + 2.9 * mm, pill_text)

    # Information card
    card_h = 50 * mm
    c.setFillColor(WHITE)
    c.roundRect(PAGE_MARGIN, PAGE_MARGIN, CONTENT_W, card_h, 4 * mm,
                stroke=0, fill=1)

    items = [
        ("REPORT ID", info.get("report_id")),
        ("GENERATED", info.get("generated")),
        ("MODEL", info.get("model")),
        ("PROJECT", info.get("project_name")),
        ("PIPELINE ID", info.get("pipeline_id")),
        ("WELD JOINT ID", info.get("weld_joint_id")),
    ]

    col_w = (CONTENT_W - 16 * mm) / 3
    for index, (label, value) in enumerate(items):
        col, row = index % 3, index // 3
        x = PAGE_MARGIN + 8 * mm + col * col_w
        top = PAGE_MARGIN + card_h - (13 if row == 0 else 31) * mm

        c.setFillColor(BLUE)
        c.setFont("Helvetica-Bold", 6.5)
        c.drawString(x, top, label)

        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 9)
        text = fit_text(value if value else "Not provided",
                        "Helvetica-Bold", 9, col_w - 5 * mm)
        c.drawString(x, top - 5.5 * mm, text)

    c.setStrokeColor(BORDER_COLOR)
    c.setLineWidth(0.6)
    mid = PAGE_MARGIN + card_h / 2
    c.line(PAGE_MARGIN + 8 * mm, mid, PAGE_MARGIN + CONTENT_W - 8 * mm, mid)

    c.restoreState()


def draw_interior(c, doc):
    W, H = PAGE_W, PAGE_H
    c.saveState()

    # Running header
    draw_logo_mark(c, PAGE_MARGIN, H - 14.2 * mm, 2.4 * mm, BLUE)
    c.setFillColor(BLUE)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(PAGE_MARGIN + 7.5 * mm, H - 12.6 * mm, "PipelineAI")
    c.setFillColor(MUTED_TEXT)
    c.setFont("Helvetica", 7.5)
    c.drawRightString(W - PAGE_MARGIN, H - 12.6 * mm,
                      "Weld Defect Classification Report")
    c.setStrokeColor(BORDER_COLOR)
    c.setLineWidth(0.6)
    c.line(PAGE_MARGIN, H - 17 * mm, W - PAGE_MARGIN, H - 17 * mm)

    # Footer
    c.line(PAGE_MARGIN, 15 * mm, W - PAGE_MARGIN, 15 * mm)
    c.setFillColor(MUTED_TEXT)
    c.setFont("Helvetica", 7)
    report_id = getattr(doc, "report_id", "") or ""
    c.drawString(PAGE_MARGIN, 9.6 * mm,
                 f"AI-assisted draft  |  {report_id}")

    cx = W - PAGE_MARGIN - 3.3 * mm
    c.setFillColor(BLUE)
    c.circle(cx, 10.6 * mm, 3.3 * mm, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.setFont("Helvetica-Bold", 7.5)
    c.drawCentredString(cx, 9.6 * mm, str(doc.page))

    c.restoreState()


# ---------------------------------------------------------
# CUSTOM FLOWABLES
# ---------------------------------------------------------

class SectionHeader(Flowable):
    """Numbered circle + blue title (+ optional subtitle) + hairline."""

    def __init__(self, number, title, subtitle=None, width=CONTENT_W):
        super().__init__()
        self.number = number
        self.title = title
        self.subtitle = subtitle
        self.width = width
        self.pad_top = 8 * mm
        self.block = 11 * mm
        self.total = self.pad_top + self.block + 3.5 * mm
        self.keepWithNext = False
        self.toc_text = f"{number}     {escape(title)}"

    def wrap(self, avail_width, avail_height):
        return self.width, self.total

    def draw(self):
        c = self.canv
        cy = self.total - self.pad_top - self.block / 2

        c.setFillColor(PALE)
        c.circle(5.4 * mm, cy, 5.4 * mm, stroke=0, fill=1)
        c.setFillColor(BLUE)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(5.4 * mm, cy - 3.1, self.number)

        c.setFillColor(DEEP_BLUE)
        c.setFont("Helvetica-Bold", 15)
        if self.subtitle:
            c.drawString(14 * mm, cy + 1.2 * mm, self.title)
            c.setFillColor(MUTED_TEXT)
            c.setFont("Helvetica", 8.3)
            c.drawString(14 * mm, cy - 4.0 * mm, self.subtitle)
        else:
            c.drawString(14 * mm, cy - 1.9 * mm, self.title)

        c.setStrokeColor(BORDER_COLOR)
        c.setLineWidth(0.6)
        c.line(0, 1.2 * mm, self.width, 1.2 * mm)


class KeyCircles(Flowable):
    """'Key takeaways' row of pale-blue circles, each with a value + label."""

    def __init__(self, items, width=CONTENT_W):
        super().__init__()
        self.items = items
        self.width = width
        self.gap = 7 * mm
        n = max(1, len(items))
        self.d = min(40 * mm, (width - (n - 1) * self.gap) / n)
        self.height = self.d + 3 * mm

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        c = self.canv
        n = len(self.items)
        total = n * self.d + (n - 1) * self.gap
        x0 = (self.width - total) / 2
        cy = self.height - self.d / 2

        for i, (value, label) in enumerate(self.items):
            cx = x0 + i * (self.d + self.gap) + self.d / 2
            c.setFillColor(PALE)
            c.circle(cx, cy, self.d / 2, stroke=0, fill=1)
            c.setStrokeColor(WHITE)
            c.setLineWidth(1.4)
            c.setFillAlpha(0)
            c.circle(cx, cy, self.d / 2 - 2.2 * mm, stroke=1, fill=0)
            c.setFillAlpha(1)

            value = str(value)
            short = len(value) <= 6
            vsize = 20 if short else 10.5
            vlines = [value] if short else wrap_text(
                value, "Helvetica-Bold", vsize, self.d * 0.66, 2)
            vlead = vsize * 1.18
            llines = wrap_text(label, "Helvetica", 6.8, self.d * 0.62, 2)
            llead = 8.4

            block = len(vlines) * vlead + 3 + len(llines) * llead
            y = cy + block / 2 - vsize * 0.82

            c.setFillColor(BLUE)
            c.setFont("Helvetica-Bold", vsize)
            for line in vlines:
                c.drawCentredString(cx, y, line)
                y -= vlead

            y -= 1
            c.setFillColor(MUTED_TEXT)
            c.setFont("Helvetica", 6.8)
            for line in llines:
                c.drawCentredString(cx, y, line)
                y -= llead


class Gauge(Flowable):
    """Ring gauge (like the 64% / 87% rings in the reference)."""

    def __init__(self, value, label, size=34 * mm):
        super().__init__()
        try:
            self.value = None if value is None else max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            self.value = None
        self.label = label
        self.size = size
        self.width = size
        self.height = size + 9 * mm

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        c = self.canv
        stroke = 3 * mm
        r = self.size / 2 - stroke / 2 - 0.5 * mm
        cx = self.size / 2
        cy = self.height - self.size / 2

        c.setLineCap(1)
        c.setLineWidth(stroke)
        c.setStrokeColor(PALE)
        c.circle(cx, cy, r, stroke=1, fill=0)

        frac = self.value or 0.0
        if frac > 0:
            c.setStrokeColor(BLUE)
            if frac >= 0.999:
                c.circle(cx, cy, r, stroke=1, fill=0)
            else:
                path = c.beginPath()
                path.arc(cx - r, cy - r, cx + r, cy + r, 90, -360 * frac)
                c.drawPath(path, stroke=1, fill=0)

        text = "N/A" if self.value is None else f"{self.value * 100:.1f}%"
        c.setFillColor(DEEP_BLUE)
        c.setFont("Helvetica-Bold", 14)
        c.drawCentredString(cx, cy - 1.7 * mm, text)

        c.setFillColor(MUTED_TEXT)
        c.setFont("Helvetica", 7.5)
        y = self.height - self.size - 4 * mm
        for line in wrap_text(self.label, "Helvetica", 7.5, self.size, 2):
            c.drawCentredString(cx, y, line)
            y -= 9


class ProbabilityBars(Flowable):
    """Horizontal rounded bars; the leading class is drawn in deep blue."""

    def __init__(self, items, width, row_h=9.5 * mm):
        super().__init__()
        self.items = items
        self.width = width
        self.row_h = row_h
        self.height = max(1, len(items)) * row_h + 2 * mm

    def wrap(self, avail_width, avail_height):
        return self.width, self.height

    def draw(self):
        c = self.canv
        label_w, pct_w = 34 * mm, 14 * mm
        track_x = label_w + 2 * mm
        track_w = self.width - track_x - pct_w - 2 * mm
        bar_h = 3.2 * mm
        top = max((p for _, p in self.items), default=0)

        for i, (name, p) in enumerate(self.items):
            p = max(0.0, min(1.0, float(p or 0)))
            row_bottom = self.height - 1 * mm - (i + 1) * self.row_h
            y = row_bottom + (self.row_h - bar_h) / 2
            leading = p == top and p > 0

            c.setFillColor(NAVY if leading else DARK_TEXT)
            c.setFont("Helvetica-Bold" if leading else "Helvetica", 8)
            c.drawString(0, y + 0.6, fit_text(
                name, "Helvetica-Bold" if leading else "Helvetica", 8, label_w))

            c.setFillColor(PALE)
            c.roundRect(track_x, y, track_w, bar_h, bar_h / 2, stroke=0, fill=1)
            if p > 0.004:
                c.setFillColor(DEEP_BLUE if leading else SKY)
                c.roundRect(track_x, y, max(bar_h, track_w * p), bar_h,
                            bar_h / 2, stroke=0, fill=1)

            c.setFillColor(NAVY if leading else MUTED_TEXT)
            c.setFont("Helvetica-Bold", 8)
            c.drawRightString(self.width, y + 0.6, f"{p * 100:.1f}%")


# ---------------------------------------------------------
# COMPOSED BLOCKS
# ---------------------------------------------------------

def make_callout(title, body_markup, styles, width=CONTENT_W):
    """Solid blue 'Why this matters' box. body_markup must already be escaped."""
    cell = [
        Paragraph(title, styles["CalloutTitle"]),
        Spacer(1, 3),
        Paragraph(body_markup, styles["CalloutText"]),
    ]
    table = Table([[cell]], colWidths=[width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DEEP_BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
    ]))
    return table


def make_panel(body_markup, styles, width=CONTENT_W):
    """Pale panel with a blue left rule (used for the disclaimer)."""
    table = Table([[Paragraph(body_markup, styles["PanelText"])]],
                  colWidths=[width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALER),
        ("LINEBEFORE", (0, 0), (0, -1), 3, BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
    ]))
    return table


def make_image_card(path, caption, styles, max_width=CONTENT_W,
                    max_height=118 * mm):
    """Image on a pale card with a caption underneath."""
    p = Path(path) if path else None

    if not p or not p.is_file():
        return Paragraph(f"{escape(caption)}: image not available.",
                         styles["SmallText"])

    image = Image(str(p))
    image._restrictSize(max_width - 14, max_height)
    image.hAlign = "CENTER"

    table = Table([[image], [Paragraph(escape(caption), styles["Caption"])]],
                  colWidths=[max_width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALER),
        ("ALIGN", (0, 0), (0, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (0, 0), 8),
        ("BOTTOMPADDING", (0, 0), (0, 0), 4),
        ("TOPPADDING", (0, 1), (0, 1), 0),
        ("BOTTOMPADDING", (0, 1), (0, 1), 8),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
    ]))
    return table


def make_toc(styles):
    toc = TableOfContents()
    toc.levelStyles = [styles["TOCLevel0"]]
    toc.dotsMinLevel = 0
    return toc


# ---------------------------------------------------------
# DOCUMENT TEMPLATE
# ---------------------------------------------------------

class ReportDocTemplate(BaseDocTemplate):
    """Cover page + interior pages, with contents tracking."""

    def __init__(self, filename, report_id="", cover_info=None, **kwargs):
        super().__init__(filename, pagesize=A4, **kwargs)
        self.report_id = report_id
        self.cover_info = cover_info or {}

        cover_frame = Frame(
            PAGE_MARGIN, PAGE_MARGIN, CONTENT_W, 20,
            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
            id="cover",
        )
        body_frame = Frame(
            PAGE_MARGIN, BODY_BOTTOM, CONTENT_W,
            PAGE_H - BODY_BOTTOM - BODY_TOP,
            leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
            id="body",
        )

        self.addPageTemplates([
            PageTemplate(id="Cover", frames=[cover_frame], onPage=draw_cover),
            PageTemplate(id="Interior", frames=[body_frame],
                         onPage=draw_interior),
        ])

    def afterFlowable(self, flowable):
        if isinstance(flowable, SectionHeader):
            self.notify("TOCEntry", (0, flowable.toc_text, self.page))