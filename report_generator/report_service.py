from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.units import mm
from reportlab.platypus import (
    CondPageBreak,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from report_generator.report_templates import (
    BLUE,
    BORDER_COLOR,
    CONTENT_W,
    PALE,
    PALER,
    VERDICT_HEX,
    Gauge,
    KeyCircles,
    ProbabilityBars,
    ReportDocTemplate,
    SectionHeader,
    get_report_styles,
    make_callout,
    make_image_card,
    make_panel,
    make_toc,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


# ---------------------------------------------------------
# SMALL HELPERS
# ---------------------------------------------------------

def _safe(value):
    """Convert values into XML-safe text for ReportLab."""
    if value is None or value == "":
        return "Not provided"
    return escape(str(value))


def _format_number(value, decimals=3):
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _format_percent(value):
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _info_grid(pairs, styles, columns=2):
    """Label-over-value cards on a pale panel (no heavy grid lines)."""
    rows = []

    for start in range(0, len(pairs), columns):
        chunk = pairs[start:start + columns]
        row = [
            [Paragraph(escape(label.upper()), styles["Label"]),
             Paragraph(_safe(value), styles["Value"])]
            for label, value in chunk
        ]
        row += [""] * (columns - len(row))
        rows.append(row)

    table = Table(rows, colWidths=[CONTENT_W / columns] * columns)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALER),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("ROUNDEDCORNERS", [6, 6, 6, 6]),
    ]))
    return table


def _stat_grid(items, styles, columns=4):
    """Big-number blocks with a blue rule on top (like the market forecasts)."""
    gap = 6 * mm
    cell_w = (CONTENT_W - gap * (columns - 1)) / columns

    col_widths, number_cols = [], []
    for index in range(columns):
        number_cols.append(len(col_widths))
        col_widths.append(cell_w)
        if index < columns - 1:
            col_widths.append(gap)

    rows = []
    for start in range(0, len(items), columns):
        chunk = items[start:start + columns]
        row = []
        for index in range(columns):
            if index < len(chunk):
                value, caption = chunk[index]
                row.append([
                    Paragraph(escape(str(value)), styles["BigNumber"]),
                    Paragraph(escape(caption), styles["BigCaption"]),
                ])
            else:
                row.append("")
            if index < columns - 1:
                row.append("")
        rows.append(row)

    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]
    for row_index in range(len(rows)):
        for col in number_cols:
            commands.append(
                ("LINEABOVE", (col, row_index), (col, row_index), 1.6, BLUE)
            )

    table = Table(rows, colWidths=col_widths)
    table.setStyle(TableStyle(commands))
    return table


def _verdict_markup(verdict):
    verdict = str(verdict or "UNKNOWN").upper()
    colour = VERDICT_HEX.get(verdict, VERDICT_HEX["UNKNOWN"])
    return (f'<font color="{colour}"><b>\u2022</b></font>&nbsp;'
            f'<b>{escape(verdict)}</b>')



def _keep_sections_together(story):
    """
    Wrap every numbered section (header + its content) so it stays on ONE
    page. If it does not fit in the space left, the whole section moves to
    the next page. Section 06 (long defect table) may still flow across
    pages, but only starts on a page with enough room for its first rows.
    """
    result, group = [], None

    def close(items):
        if items[0].number == "06":
            result.append(CondPageBreak(90 * mm))
            result.extend(items)
        else:
            result.append(KeepTogether(items))

    for item in story:
        if isinstance(item, SectionHeader):
            if group:
                close(group)
            group = [item]
        elif group is not None:
            if not isinstance(item, (PageBreak, CondPageBreak)):
                group.append(item)
        else:
            result.append(item)

    if group:
        close(group)

    return result


# ---------------------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------------------

def generate_classification_report(
    inspection_result: dict,
    report_metadata: dict,
    original_image_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Generate a Weld Defect Classification Report from an existing
    PipelineAI inspection result.

    This function does not execute or load the ML model.
    """

    if not isinstance(inspection_result, dict):
        raise TypeError("inspection_result must be a dictionary.")

    if not isinstance(report_metadata, dict):
        raise TypeError("report_metadata must be a dictionary.")

    if not inspection_result.get("prediction"):
        raise ValueError("Inspection result does not contain a prediction.")

    output_dir = Path(output_dir) if output_dir is not None else DEFAULT_REPORT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    report_id = f"PAI-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"
    created_at = datetime.now().astimezone()

    pdf_path = output_dir / f"{report_id}.pdf"
    json_path = output_dir / f"{report_id}.json"

    styles = get_report_styles()
    story = []

    summary = inspection_result.get("summary", {}) or {}
    defects = inspection_result.get("defects", []) or []
    artifacts = inspection_result.get("artifacts", {}) or {}
    scale = inspection_result.get("scale", {}) or {}
    probabilities = inspection_result.get("mean_probabilities", {}) or {}

    prediction = inspection_result.get("prediction")
    confidence = inspection_result.get("confidence")
    total_regions = summary.get("total_regions", len(defects))

    cover_info = {
        "report_id": report_id,
        "generated": created_at.strftime("%d %B %Y, %H:%M"),
        "model": inspection_result.get("model"),
        "project_name": report_metadata.get("project_name"),
        "pipeline_id": report_metadata.get("pipeline_id"),
        "weld_joint_id": report_metadata.get("weld_joint_id"),
    }

    # -----------------------------------------------------
    # COVER (drawn by the Cover page template) + CONTENTS
    # -----------------------------------------------------

    story.append(Spacer(1, 1))
    story.append(NextPageTemplate("Interior"))
    story.append(PageBreak())

    story.append(Paragraph("Contents", styles["ContentsTitle"]))
    story.append(make_toc(styles))

    # -----------------------------------------------------
    # 01 EXECUTIVE SUMMARY
    # -----------------------------------------------------

    story.append(SectionHeader("01", "Executive Summary",
                               "The AI result at a glance"))

    patches = summary.get("classified_patches", 0)
    story.append(Paragraph(
        f"PipelineAI classified this radiograph as predominantly "
        f"<b>{_safe(prediction)}</b> with a mean confidence of "
        f"<b>{_format_percent(confidence)}</b> across {_safe(patches)} "
        f"weld-region patches. <b>{_safe(total_regions)}</b> candidate "
        f"region(s) were generated for engineer review.",
        styles["Lead"],
    ))

    story.append(KeyCircles([
        (prediction, "Predicted defect"),
        (_format_percent(confidence).replace(".00", ""), "Overall confidence"),
        (total_regions, "Candidate regions"),
        (summary.get("exceeds", 0), "Exceeding configured limit"),
    ]))
    story.append(Spacer(1, 8 * mm))

    story.append(make_callout(
        "Why this matters",
        "These findings are AI-assisted candidates, not an acceptance "
        "decision. Each region must be verified against the original "
        "radiograph by a qualified welding / inspection engineer.",
        styles,
    ))

    # -----------------------------------------------------
    # 02 INSPECTION INFORMATION
    # -----------------------------------------------------

    story.append(SectionHeader("02", "Inspection Information",
                               "Project, joint and inspector details"))

    metadata_fields = [
        ("Project Name", "project_name"),
        ("Pipeline ID", "pipeline_id"),
        ("Weld Joint ID", "weld_joint_id"),
        ("Inspection Date", "inspection_date"),
        ("Inspection Method", "inspection_method"),
        ("Location", "inspection_location"),
        ("Inspector Name", "inspector_name"),
        ("Inspector ID", "inspector_id"),
    ]
    story.append(_info_grid(
        [(label, report_metadata.get(key)) for label, key in metadata_fields],
        styles,
    ))

    # -----------------------------------------------------
    # 03 ORIGINAL RADIOGRAPH
    # -----------------------------------------------------

    dims = inspection_result.get("image_dimensions", {}) or {}

    block = [
        SectionHeader("03", "Original Radiograph",
                      "Image submitted for analysis"),
        _info_grid([
            ("Uploaded image", inspection_result.get("image")),
            ("Dimensions",
             f"{dims.get('width', 'N/A')} \u00d7 {dims.get('height', 'N/A')} pixels"),
        ], styles),
        Spacer(1, 4 * mm),
        make_image_card(original_image_path,
                        "Original uploaded radiographic image", styles),
    ]
    story.extend(block)

    # -----------------------------------------------------
    # 04 AI CLASSIFICATION RESULTS
    # -----------------------------------------------------

    story.append(SectionHeader("04", "AI Classification Results",
                               "Patch-level model output"))

    left_w = 34 * mm
    layout = Table(
        [[
            Gauge(confidence, "Overall confidence", size=left_w),
            Gauge(inspection_result.get("patch_vote_ratio"),
                  "Patch vote ratio", size=left_w),
            "",
            ProbabilityBars(
                [(name, value) for name, value in probabilities.items()],
                width=CONTENT_W - 2 * left_w - 8 * mm,
            ),
        ]],
        colWidths=[left_w, left_w, 8 * mm, CONTENT_W - 2 * left_w - 8 * mm],
    )
    layout.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(layout)
    story.append(Spacer(1, 4 * mm))
    story.append(_info_grid([
        ("Predicted defect", prediction),
        ("Architecture", inspection_result.get("architecture")),
    ], styles))

    # -----------------------------------------------------
    # 05 EXPLAINABILITY AND VISUAL EVIDENCE
    # -----------------------------------------------------

    story.append(SectionHeader("05", "Visual Evidence",
                               "Explainability overlay and defect location map"))
    story.append(make_image_card(
        artifacts.get("inspection_overlay"),
        "Inspection overlay showing candidate regions", styles,
        max_height=88 * mm,
    ))
    story.append(Spacer(1, 5 * mm))
    story.append(make_image_card(
        artifacts.get("defect_location_map"),
        "Defect location map", styles,
        max_height=88 * mm,
    ))

    # -----------------------------------------------------
    # 06 DETECTED REGIONS AND MEASUREMENTS
    # -----------------------------------------------------

    story.append(SectionHeader("06", "Detected Regions",
                               "Candidate locations and measurements"))

    warning_text = inspection_result.get("measurement_warning")
    if warning_text:
        story.append(make_callout(
            "Measurement notice", _safe(warning_text), styles))
        story.append(Spacer(1, 5 * mm))

    if defects:
        header_labels = [
            "ID", "Class", "Confidence", "Start<br/>(mm)", "End<br/>(mm)",
            "Length<br/>(mm)", "Width<br/>(mm)", "Size<br/>(mm)", "Verdict",
        ]
        defect_rows = [[Paragraph(label, styles["TableHeader"])
                        for label in header_labels]]

        for defect in defects:
            defect_rows.append([
                Paragraph(_safe(defect.get("id", "N/A")), styles["TableCellBold"]),
                Paragraph(_safe(defect.get("class")), styles["TableCell"]),
                Paragraph(_format_percent(defect.get("class_probability")),
                          styles["TableCell"]),
                Paragraph(_format_number(defect.get("start_mm"), 2), styles["TableCell"]),
                Paragraph(_format_number(defect.get("end_mm"), 2), styles["TableCell"]),
                Paragraph(_format_number(defect.get("length_along_mm"), 2), styles["TableCell"]),
                Paragraph(_format_number(defect.get("length_across_mm"), 2), styles["TableCell"]),
                Paragraph(_format_number(defect.get("size_mm"), 2), styles["TableCellBold"]),
                Paragraph(_verdict_markup(defect.get("verdict")), styles["TableCell"]),
            ])

        widths = [9, 30, 18, 18, 18, 20, 19, 18, 24]
        table = Table(defect_rows, colWidths=[w * mm for w in widths],
                      repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PALE),
            ("LINEBELOW", (0, 0), (-1, 0), 1.4, BLUE),
            ("LINEBELOW", (0, 1), (-1, -1), 0.5, BORDER_COLOR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(table)
    else:
        story.append(make_panel(
            "No candidate defect regions were returned by the inspection "
            "pipeline.", styles))

    story.append(Spacer(1, 6 * mm))
    story.append(_info_grid([
        ("Scale", f"{_format_number(scale.get('mm_per_pixel'), 5)} mm / pixel"),
        ("Scale source", scale.get("source")),
        ("Estimated scale", "Yes" if scale.get("is_estimate") else "No"),
    ], styles, columns=3))

    # -----------------------------------------------------
    # 07 INSPECTION SUMMARY
    # -----------------------------------------------------

    story.append(SectionHeader("07", "Inspection Summary",
                               "Counts across the full radiograph"))
    story.append(Spacer(1, 2 * mm))
    story.append(_stat_grid([
        (summary.get("total_regions", 0), "Total candidate regions"),
        (summary.get("classified_patches", 0), "Classified patches"),
        (summary.get("gradcam_patches", 0), "Grad-CAM patches"),
        (f"{summary.get('roi_coverage_percent', 0)}%", "ROI coverage"),
        (summary.get("within", 0), "Within configured limit"),
        (summary.get("borderline", 0), "Borderline"),
        (summary.get("exceeds", 0), "Exceeding configured limit"),
        (summary.get("unknown", 0), "Unknown"),
    ], styles))

    # -----------------------------------------------------
    # 08 WARNINGS AND LIMITATIONS
    # -----------------------------------------------------

    story.append(SectionHeader("08", "Warnings and Limitations",
                               "Read before relying on any result"))

    warning_items = list(inspection_result.get("warnings", []) or [])
    if not warning_items:
        warning_items.append("No additional pipeline warnings were returned.")

    warning_rows = [
        [Paragraph(f"{index:02d}", styles["NumberCell"]),
         Paragraph(_safe(item), styles["BodyTextCustom"])]
        for index, item in enumerate(warning_items, start=1)
    ]
    warning_table = Table(warning_rows, colWidths=[12 * mm, CONTENT_W - 12 * mm])
    warning_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(warning_table)

    # -----------------------------------------------------
    # 09 ENGINEER REVIEW AND VERIFICATION
    # -----------------------------------------------------

    review_header = [
        SectionHeader("09", "Engineer Review",
                      "Verification and sign-off"),
        Paragraph(
            "AI-generated findings require review by a qualified welding / "
            "inspection engineer. The AI classification and candidate "
            "measurements do not constitute an acceptance decision.",
            styles["BodyTextCustom"],
        ),
        Spacer(1, 3 * mm),
    ]

    def label(text):
        return Paragraph(escape(text.upper()), styles["Label"])

    review_rows = [
        [label("Engineer remarks"), ""],
        [label("Verification decision"),
         Paragraph("[&nbsp;&nbsp;&nbsp;] Accepted &nbsp;&nbsp;&nbsp;&nbsp; "
                   "[&nbsp;&nbsp;&nbsp;] Rejected &nbsp;&nbsp;&nbsp;&nbsp; "
                   "[&nbsp;&nbsp;&nbsp;] Pending", styles["TableCell"])],
        [label("Engineer name"), ""],
        [label("Signature"), ""],
        [label("Verification date"), ""],
    ]
    review_table = Table(
        review_rows,
        colWidths=[46 * mm, CONTENT_W - 46 * mm],
        rowHeights=[24 * mm, 13 * mm, 13 * mm, 20 * mm, 13 * mm],
    )
    review_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALER),
        ("LINEBELOW", (0, 0), (-1, -1), 0.6, BORDER_COLOR),
        ("LINEABOVE", (0, 0), (-1, 0), 1.4, BLUE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))

    disclaimer = make_panel(
        "<b>IMPORTANT DISCLAIMER</b><br/>"
        "This document is an AI-assisted draft generated by PipelineAI. "
        "Candidate regions and measurements require verification against "
        "the original radiograph and applicable approved procedures. "
        "Configured limits are not an automated API 1104 or ASME B31.8 "
        "compliance determination. This report is not an official signed "
        "inspection or acceptance certificate.",
        styles,
    )

    story.extend(review_header + [review_table, Spacer(1, 6 * mm), disclaimer])

    # -----------------------------------------------------
    # BUILD PDF (multiBuild so the contents page gets page numbers)
    # -----------------------------------------------------

    document = ReportDocTemplate(
        str(pdf_path),
        report_id=report_id,
        cover_info=cover_info,
        title="PipelineAI Weld Defect Classification Report",
        author="PipelineAI",
        subject="AI-assisted weld defect classification",
    )
    document.multiBuild(_keep_sections_together(story))

    # -----------------------------------------------------
    # SAVE REPORT DATA AS JSON
    # -----------------------------------------------------

    report_data = {
        "report_id": report_id,
        "generated_at": created_at.isoformat(),
        "status": "PENDING ENGINEER VERIFICATION",
        "metadata": report_metadata,
        "inspection_result": inspection_result,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report_data, file, indent=4, ensure_ascii=False, default=str)

    return {
        "report_id": report_id,
        "status": "PENDING ENGINEER VERIFICATION",
        "pdf_path": str(pdf_path),
        "json_path": str(json_path),
    }