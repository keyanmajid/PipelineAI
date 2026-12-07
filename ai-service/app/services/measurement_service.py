
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_closing,
    distance_transform_edt,
    label,
)


DEFAULT_ACCEPT_LIMITS_MM = {
    "Porosity": 25.0,
    "Lack of Penetration": 20.0,
    "Crack": 0.0,
}

DEFAULT_SCALE_MM_PER_PX = 0.25  # Placeholder only; not a real calibration.


def fast_close(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Close small gaps in a binary region using distance transforms."""
    mask = np.asarray(mask, dtype=bool)

    if radius <= 0 or not mask.any():
        return mask.copy()

    padding = radius + 2
    padded = np.pad(mask, padding, mode="constant")

    dilated = (
        distance_transform_edt(~padded) <= radius
    )[padding:-padding, padding:-padding]

    dilated_padded = np.pad(dilated, padding, mode="edge")

    if dilated_padded.all():
        return np.ones_like(mask, dtype=bool)

    closed = (
        distance_transform_edt(dilated_padded) > radius
    )[padding:-padding, padding:-padding]

    return closed.astype(bool)


def extract_bounding_boxes(
    region_mask: np.ndarray,
    heatmap: np.ndarray | None = None,
    min_area: int = 80,
    padding: int = 5,
) -> list[dict]:
    """Convert connected candidate regions into padded bounding boxes."""
    region_mask = np.asarray(region_mask, dtype=bool)

    if region_mask.ndim != 2:
        raise ValueError("region_mask must be a 2D array.")

    height, width = region_mask.shape
    if heatmap is None:
        heatmap = np.zeros((height, width), dtype=np.float32)
    else:
        heatmap = np.asarray(heatmap, dtype=np.float32)

    if heatmap.shape != region_mask.shape:
        raise ValueError("heatmap and region_mask must have the same shape.")

    components, count = label(region_mask)
    boxes = []

    for component_id in range(1, count + 1):
        component = components == component_id
        area = int(component.sum())

        if area < int(min_area):
            continue

        ys, xs = np.where(component)

        raw_x1 = int(xs.min())
        raw_y1 = int(ys.min())
        raw_x2 = int(xs.max()) + 1
        raw_y2 = int(ys.max()) + 1

        boxes.append({
            "x1": max(0, raw_x1 - padding),
            "y1": max(0, raw_y1 - padding),
            "x2": min(width, raw_x2 + padding),
            "y2": min(height, raw_y2 + padding),

            # Unpadded coordinates are used for measurements.
            "rx1": raw_x1,
            "ry1": raw_y1,
            "rx2": raw_x2,
            "ry2": raw_y2,

            "area": area,
            "score": float(heatmap[component].mean()),
        })

    return boxes


def classify_region_by_overlap(
    box: dict,
    patch_results: list[dict],
    class_names: list[str],
) -> dict:
    """
    Assign a region class using overlap-area-weighted patch probabilities.

    Returns the most likely defect class (excluding No Defect), its
    probability, and the average probability of any defect.
    """
    class_count = len(class_names)
    accumulated = np.zeros(class_count, dtype=np.float64)
    total_overlap = 0.0

    for result in patch_results:
        patch_box = result.get("box")

        if patch_box is None:
            # Also accept the x1/y1/x2/y2 format from model_service.py.
            patch_box = (
                result["x1"],
                result["y1"],
                result["x2"],
                result["y2"],
            )

        px1, py1, px2, py2 = patch_box

        overlap_width = max(
            0,
            min(box["rx2"], px2) - max(box["rx1"], px1),
        )
        overlap_height = max(
            0,
            min(box["ry2"], py2) - max(box["ry1"], py1),
        )

        overlap_area = float(overlap_width * overlap_height)

        if overlap_area <= 0:
            continue

        probabilities = result.get("probabilities")

        if isinstance(probabilities, dict):
            probabilities = [
                probabilities[name] for name in class_names
            ]

        probabilities = np.asarray(
            probabilities,
            dtype=np.float64,
        )

        if probabilities.size != class_count:
            raise ValueError(
                "Patch probability count does not match class_names."
            )

        accumulated += overlap_area * probabilities
        total_overlap += overlap_area

    if total_overlap <= 0:
        return {
            "class": None,
            "class_probability": 0.0,
            "defect_probability": 0.0,
            "class_probabilities": {},
        }

    mean_probabilities = accumulated / total_overlap

    if class_count < 2:
        selected_index = 0
    else:
        selected_index = 1 + int(np.argmax(mean_probabilities[1:]))

    return {
        "class": class_names[selected_index],
        "class_probability": float(mean_probabilities[selected_index]),
        "defect_probability": float(1.0 - mean_probabilities[0]),
        "class_probabilities": {
            name: float(mean_probabilities[index])
            for index, name in enumerate(class_names)
        },
    }


def resolve_scale(
    image_axis_length: int,
    scale_mm_per_px: float | None = None,
    image_length_mm: float | None = None,
    calibration: tuple[float, float] | None = None,
    estimated_mm_per_px: float = DEFAULT_SCALE_MM_PER_PX,
) -> dict:
    """Resolve a physical image scale, preferring actual calibration."""
    if scale_mm_per_px is not None:
        if scale_mm_per_px <= 0:
            raise ValueError("scale_mm_per_px must be greater than zero.")

        return {
            "mm_per_pixel": float(scale_mm_per_px),
            "source": "scale_mm_per_px",
            "is_estimate": False,
        }

    if image_length_mm is not None:
        if image_length_mm <= 0:
            raise ValueError("image_length_mm must be greater than zero.")

        return {
            "mm_per_pixel": float(image_length_mm) / image_axis_length,
            "source": "image_length_mm",
            "is_estimate": False,
        }

    if calibration is not None:
        pixel_length, real_length_mm = calibration

        if pixel_length <= 0 or real_length_mm <= 0:
            raise ValueError("Calibration values must both be greater than zero.")

        return {
            "mm_per_pixel": float(real_length_mm) / float(pixel_length),
            "source": "calibration_feature",
            "is_estimate": False,
        }

    if estimated_mm_per_px <= 0:
        raise ValueError("estimated_mm_per_px must be greater than zero.")

    return {
        "mm_per_pixel": float(estimated_mm_per_px),
        "source": "estimated_placeholder",
        "is_estimate": True,
    }


def _verdict(
    defect_class: str | None,
    size_mm: float,
    limits_mm: dict[str, float],
    tolerance_mm: float,
) -> tuple[str, str]:
    if defect_class is None or defect_class not in limits_mm:
        return "UNKNOWN", "No acceptance limit is configured for this class."

    limit = float(limits_mm[defect_class])

    if limit <= 0:
        return "EXCEEDS", "The configured limit does not allow this indication."

    if size_mm > limit + tolerance_mm:
        return "EXCEEDS", f"{size_mm:.1f} mm is above the {limit:g} mm limit."

    if size_mm <= limit - tolerance_mm:
        return "WITHIN", f"{size_mm:.1f} mm is within the {limit:g} mm limit."

    return (
        "BORDERLINE",
        f"Size is within {tolerance_mm:.1f} mm of the {limit:g} mm limit.",
    )


def measure_defects(
    boxes: list[dict],
    patch_results: list[dict],
    class_names: list[str],
    image_width: int,
    image_height: int,
    *,
    measure_axis: str = "x",
    datum_px: float | None = None,
    direction: int = 1,
    scale_mm_per_px: float | None = None,
    image_length_mm: float | None = None,
    calibration: tuple[float, float] | None = None,
    estimated_mm_per_px: float = DEFAULT_SCALE_MM_PER_PX,
    acceptance_limits_mm: dict[str, float] | None = None,
    acceptance_tolerance_mm: float | None = None,
    location_tolerance_px: int = 14,
    roi_mask: np.ndarray | None = None,
    circumference_mm: float | None = None,
) -> dict:
    """
    Measure candidate regions and produce preliminary comparisons.

    Measurements are image-space bounding-box measurements. They are not
    validated physical defect dimensions.
    """
    if measure_axis not in ("x", "y"):
        raise ValueError("measure_axis must be 'x' or 'y'.")

    if direction not in (-1, 1):
        raise ValueError("direction must be either -1 or +1.")

    axis_length = image_width if measure_axis == "x" else image_height
    across_length = image_height if measure_axis == "x" else image_width

    datum = (
        0.0 if direction == 1 else float(axis_length)
    ) if datum_px is None else float(datum_px)

    if not 0 <= datum <= axis_length:
        raise ValueError("datum_px must lie within the measured image axis.")

    scale = resolve_scale(
        axis_length,
        scale_mm_per_px=scale_mm_per_px,
        image_length_mm=image_length_mm,
        calibration=calibration,
        estimated_mm_per_px=estimated_mm_per_px,
    )

    mm_per_px = scale["mm_per_pixel"]
    limits = (
        DEFAULT_ACCEPT_LIMITS_MM.copy()
        if acceptance_limits_mm is None
        else dict(acceptance_limits_mm)
    )

    tolerance_mm = (
        float(acceptance_tolerance_mm)
        if acceptance_tolerance_mm is not None
        else 2.0 * location_tolerance_px * mm_per_px
    )

    if tolerance_mm < 0:
        raise ValueError("acceptance_tolerance_mm cannot be negative.")

    def roi_centre_across(along_start: int, along_end: int) -> float:
        if roi_mask is None:
            return across_length / 2.0

        roi = np.asarray(roi_mask, dtype=bool)

        if roi.shape != (image_height, image_width):
            raise ValueError("roi_mask dimensions do not match the image.")

        lo = max(0, min(axis_length, int(along_start)))
        hi = max(lo, min(axis_length, int(along_end)))

        if measure_axis == "x":
            subset = roi[:, lo:hi]
            indices = np.where(subset)[0]
        else:
            subset = roi[lo:hi, :]
            indices = np.where(subset)[1]

        return float(indices.mean()) if indices.size else across_length / 2.0

    records = []

    for box in boxes:
        if measure_axis == "x":
            along_lo, along_hi = box["rx1"], box["rx2"]
            across_lo, across_hi = box["ry1"], box["ry2"]
        else:
            along_lo, along_hi = box["ry1"], box["ry2"]
            across_lo, across_hi = box["rx1"], box["rx2"]

        first = direction * (along_lo - datum)
        second = direction * (along_hi - datum)

        start_px = min(first, second)
        end_px = max(first, second)

        near_px = along_lo if direction == 1 else along_hi
        far_px = along_hi if direction == 1 else along_lo

        along_px = end_px - start_px
        across_px = across_hi - across_lo
        largest_dimension_px = max(along_px, across_px)
        size_mm = largest_dimension_px * mm_per_px

        class_result = classify_region_by_overlap(
            box,
            patch_results,
            class_names,
        )

        verdict, explanation = _verdict(
            class_result["class"],
            size_mm,
            limits,
            tolerance_mm,
        )

        across_centre = (across_lo + across_hi) / 2.0
        roi_centre = roi_centre_across(along_lo, along_hi)

        record = {
            "box": box,
            "class": class_result["class"],
            "class_probability": class_result["class_probability"],
            "defect_probability": class_result["defect_probability"],
            "class_probabilities": class_result["class_probabilities"],

            "start_px": start_px,
            "end_px": end_px,
            "centre_px": (start_px + end_px) / 2.0,
            "length_along_px": along_px,
            "length_across_px": across_px,
            "largest_dimension_px": largest_dimension_px,

            "start_mm": start_px * mm_per_px,
            "end_mm": end_px * mm_per_px,
            "centre_mm": ((start_px + end_px) / 2.0) * mm_per_px,
            "length_along_mm": along_px * mm_per_px,
            "length_across_mm": across_px * mm_per_px,
            "size_mm": size_mm,

            "near_pixel": near_px,
            "far_pixel": far_px,
            "across_centre_px": across_centre,
            "offset_from_roi_centre_px": across_centre - roi_centre,

            "verdict": verdict,
            "verdict_explanation": explanation,
            "limit_mm": limits.get(class_result["class"]),

            "gap_to_next_px": None,
            "gap_to_next_mm": None,
            "centre_distance_to_next_mm": None,
            "straight_line_distance_to_next_mm": None,
        }

        if circumference_mm is not None and circumference_mm > 0:
            angle = (
                across_centre * mm_per_px
                / float(circumference_mm)
                * 360.0
            ) % 360.0

            record["circumference_angle_degrees"] = angle
        else:
            record["circumference_angle_degrees"] = None

        records.append(record)

    records.sort(key=lambda item: item["start_px"])

    for index, record in enumerate(records, start=1):
        record["id"] = index

    for index in range(len(records) - 1):
        current = records[index]
        following = records[index + 1]

        gap_px = max(
            0.0,
            following["start_px"] - current["end_px"],
        )

        centre_distance_px = (
            following["centre_px"] - current["centre_px"]
        )

        straight_line_px = math.hypot(
            following["centre_px"] - current["centre_px"],
            following["across_centre_px"] - current["across_centre_px"],
)

        current["gap_to_next_px"] = gap_px
        current["gap_to_next_mm"] = gap_px * mm_per_px
        current["centre_distance_to_next_mm"] = (
            abs(centre_distance_px) * mm_per_px
        )
        current["straight_line_distance_to_next_mm"] = (
            straight_line_px * mm_per_px
        )

    summary = {
        "total_regions": len(records),
        "exceeds": sum(r["verdict"] == "EXCEEDS" for r in records),
        "borderline": sum(r["verdict"] == "BORDERLINE" for r in records),
        "within": sum(r["verdict"] == "WITHIN" for r in records),
        "unknown": sum(r["verdict"] == "UNKNOWN" for r in records),
    }

    return {
        "records": records,
        "summary": summary,
        "scale": scale,
        "measurement_settings": {
            "axis": measure_axis,
            "datum_px": datum,
            "direction": direction,
            "tolerance_mm": tolerance_mm,
            "location_tolerance_px": location_tolerance_px,
            "acceptance_limits_mm": limits,
            "circumference_mm": circumference_mm,
        },
        "measurement_warning": (
            "Measurements are estimated and must not be used for acceptance."
            if scale["is_estimate"]
            else "Measurements use the supplied calibration but still require "
                 "verification on the original radiograph."
        ),
    }
