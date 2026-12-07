
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    binary_opening,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    label,
)
from scipy.signal import find_peaks

from . import model_service
from .gradcam_service import (
    build_probability_map,
    detect_dark_anomalies,
    generate_gradcam,
    make_evidence_region,
    make_patch_gray,
)
from .measurement_service import (
    extract_bounding_boxes,
    fast_close,
    measure_defects,
)


# ============================================================
# DEFAULT INSPECTION SETTINGS — based on reference notebook v20
# ============================================================

CLASS_NAMES = [
    "No Defect",
    "Lack of Penetration",
    "Porosity",
    "Crack",
]

PATCH_SIZE = 224
STRIDE = 112
BATCH_SIZE = 4

CONFIDENCE_THRESHOLD = 0.65
CAM_SOURCE = "multi"

REGION_MODE = "gradcam"
REGION_LEVEL = 0.40
PROB_LEVEL = 0.50

WELD_ROI_MODE = "rails"
WELD_ORIENTATION = "horizontal"
RAIL_SEARCH_FRAC = 0.40
RAIL_INSET_FRAC = 0.01
WELD_BANDS = [(0.10, 0.92)]
WELD_POLYGONS = None

ROI_GROW_PX = 0
EXCLUDE_RECTS = []
EXCLUDE_BACKGROUND = True
PIPE_EDGE_MARGIN_FRAC = 0.04
MIN_ROI_OVERLAP = 0.50

DARK_GATE = {
    "z_seed": 4.0,
    "z_grow": 2.0,
    "min_area": 80,
    "close_radius": 3,
    "tolerance_px": 7,
    "border": 4,
}

BOX_MIN_AREA = 80
BOX_PADDING = 5
MERGE_GAP = 3

MEASURE_AXIS = "x"
DATUM_PX = None
DIRECTION = 1

SCALE_MM_PER_PX = None
IMAGE_LENGTH_MM = None
CALIBRATION = None
ESTIMATED_MM_PER_PX = 0.25
CIRCUMFERENCE_MM = None

ACCEPTANCE_LIMITS_MM = {
    "Porosity": 25.0,
    "Lack of Penetration": 20.0,
    "Crack": 0.0,
}

ACCEPTANCE_TOLERANCE_MM = None
LOCATION_TOLERANCE_PX = 14

SAVE_CSV = True
SAVE_OVERLAY = True
SAVE_LOCATION_MAP = True

SHOW_CLASSIFIER_ONLY_BOXES = False


# ============================================================
# BASIC HELPERS
# ============================================================

def _disk(radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def _json_safe(value: Any):
    """Convert NumPy/PyTorch values into JSON-compatible Python values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if torch.is_tensor(value):
        return value.detach().cpu().tolist()

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    return value


def _get_settings(overrides: dict | None = None) -> dict:
    """Build per-request settings without modifying module-level defaults."""
    settings = {
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "batch_size": BATCH_SIZE,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "cam_source": CAM_SOURCE,
        "region_mode": REGION_MODE,
        "region_level": REGION_LEVEL,
        "prob_level": PROB_LEVEL,
        "weld_roi_mode": WELD_ROI_MODE,
        "weld_orientation": WELD_ORIENTATION,
        "rail_search_frac": RAIL_SEARCH_FRAC,
        "rail_inset_frac": RAIL_INSET_FRAC,
        "weld_bands": WELD_BANDS,
        "weld_polygons": WELD_POLYGONS,
        "roi_grow_px": ROI_GROW_PX,
        "exclude_rects": EXCLUDE_RECTS,
        "exclude_background": EXCLUDE_BACKGROUND,
        "pipe_edge_margin_frac": PIPE_EDGE_MARGIN_FRAC,
        "min_roi_overlap": MIN_ROI_OVERLAP,
        "dark_gate": DARK_GATE.copy(),
        "box_min_area": BOX_MIN_AREA,
        "box_padding": BOX_PADDING,
        "merge_gap": MERGE_GAP,
        "measure_axis": MEASURE_AXIS,
        "datum_px": DATUM_PX,
        "direction": DIRECTION,
        "scale_mm_per_px": SCALE_MM_PER_PX,
        "image_length_mm": IMAGE_LENGTH_MM,
        "calibration": CALIBRATION,
        "estimated_mm_per_px": ESTIMATED_MM_PER_PX,
        "circumference_mm": CIRCUMFERENCE_MM,
        "acceptance_limits_mm": ACCEPTANCE_LIMITS_MM.copy(),
        "acceptance_tolerance_mm": ACCEPTANCE_TOLERANCE_MM,
        "location_tolerance_px": LOCATION_TOLERANCE_PX,
        "save_csv": SAVE_CSV,
        "save_overlay": SAVE_OVERLAY,
        "save_location_map": SAVE_LOCATION_MAP,
        "show_classifier_only_boxes": SHOW_CLASSIFIER_ONLY_BOXES,
    }

    if overrides:
        settings.update(overrides)

    if settings["patch_size"] != 224:
        raise ValueError(
            "This SG-DINOv2 checkpoint expects 224x224 input patches."
        )

    if settings["stride"] <= 0 or settings["stride"] > settings["patch_size"]:
        raise ValueError("Invalid patch stride.")

    if settings["batch_size"] <= 0:
        raise ValueError("batch_size must be positive.")

    if settings["cam_source"] not in ("cam10", "cam11", "multi"):
        raise ValueError("cam_source must be cam10, cam11 or multi.")

    if settings["region_mode"] not in ("gradcam", "probmap"):
        raise ValueError("region_mode must be gradcam or probmap.")

    if settings["weld_roi_mode"] not in (
        "rails", "bands", "polygon", "none"
    ):
        raise ValueError("Invalid weld_roi_mode.")

    if settings["weld_orientation"] not in ("horizontal", "vertical"):
        raise ValueError("Invalid weld_orientation.")

    if settings["measure_axis"] not in ("x", "y"):
        raise ValueError("measure_axis must be x or y.")

    if settings["direction"] not in (-1, 1):
        raise ValueError("direction must be -1 or +1.")

    if not 0 <= settings["min_roi_overlap"] <= 1:
        raise ValueError("min_roi_overlap must be between 0 and 1.")

    return settings


# ============================================================
# PIPE BODY MASK AND WELD ROI
# ============================================================

def pipe_body_mask(
    image: Image.Image,
    margin_fraction: float,
) -> np.ndarray:
    gray = (
        np.asarray(image.convert("L"), dtype=np.float32)
        / 255.0
    )

    blurred = gaussian_filter(gray, sigma=3.0)
    threshold = 0.35 * float(np.percentile(blurred, 95))

    mask = binary_opening(
        blurred > threshold,
        structure=_disk(3),
    )

    components, count = label(mask)

    if count == 0:
        return np.ones(gray.shape, dtype=bool)

    sizes = np.bincount(components.ravel())
    sizes[0] = 0

    largest_component = components == int(sizes.argmax())
    largest_component = binary_fill_holes(largest_component)

    if margin_fraction <= 0:
        return largest_component.astype(bool)

    return (
        distance_transform_edt(largest_component)
        > margin_fraction * min(largest_component.shape)
    )


def rails_roi(
    image: Image.Image,
    orientation: str,
    search_fraction: float,
    inset_fraction: float,
) -> tuple[np.ndarray, list[str]]:
    """Find two bright weld rails and return the region between them."""
    gray = (
        np.asarray(image.convert("L"), dtype=np.float32)
        / 255.0
    )

    body = pipe_body_mask(image, 0.0)

    if orientation == "vertical":
        gray = gray.T
        body = body.T

    height, width = gray.shape

    rows = np.where(body.sum(axis=1) > 0.5 * width)[0]

    if len(rows) < 20:
        raise ValueError(
            "Could not identify enough pipe-body rows for rails ROI. "
            "Try weld_roi_mode='bands' or 'polygon'."
        )

    body_start = int(rows.min())
    body_end = int(rows.max())
    body_span = body_end - body_start

    profile = np.zeros(height, dtype=np.float32)

    for y in range(body_start, body_end + 1):
        if body[y].any():
            profile[y] = np.median(gray[y][body[y]])

    profile = gaussian_filter1d(
        profile,
        sigma=max(1.5, body_span / 300.0),
    )

    peaks, properties = find_peaks(
        profile[body_start:body_end + 1],
        prominence=0.03,
    )

    peaks = peaks + body_start
    prominences = properties["prominences"]

    top_candidates = [
        (p, prominence)
        for p, prominence in zip(peaks, prominences)
        if p < body_start + search_fraction * body_span
    ]

    bottom_candidates = [
        (p, prominence)
        for p, prominence in zip(peaks, prominences)
        if p > body_end - search_fraction * body_span
    ]

    warnings = []

    if top_candidates and bottom_candidates:
        top_rail = int(max(top_candidates, key=lambda item: item[1])[0])
        bottom_rail = int(max(bottom_candidates, key=lambda item: item[1])[0])

        if bottom_rail - top_rail < 0.3 * body_span:
            top_rail = None
            bottom_rail = None
    else:
        top_rail = None
        bottom_rail = None

    if top_rail is None:
        top_rail = body_start + int(0.10 * body_span)
        bottom_rail = body_end - int(0.10 * body_span)

        warnings.append(
            "Two bright rails were not confidently identified. "
            "The central 80% of the pipe body was used instead. "
            "Inspect the ROI overlay."
        )

    inset = int(inset_fraction * body_span)

    core = np.zeros((height, width), dtype=bool)
    core[
        top_rail + inset:bottom_rail - inset,
        :
    ] = True

    if orientation == "vertical":
        core = core.T

    return core, warnings


def bands_roi(
    shape: tuple[int, int],
    bands: list[tuple[float, float]],
    orientation: str,
) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)

    for start_fraction, end_fraction in bands:
        if not (
            0 <= start_fraction < end_fraction <= 1
        ):
            raise ValueError("Each ROI band must satisfy 0 <= start < end <= 1.")

        if orientation == "horizontal":
            mask[
                int(start_fraction * height):
                int(end_fraction * height),
                :
            ] = True
        else:
            mask[
                :,
                int(start_fraction * width):
                int(end_fraction * width),
            ] = True

    return mask


def polygon_roi(
    shape: tuple[int, int],
    polygons: list | None,
) -> np.ndarray:
    if not polygons:
        raise ValueError(
            "Polygon ROI mode requires weld_polygons."
        )

    height, width = shape
    mask_image = Image.new("L", (width, height), 0)
    drawing = ImageDraw.Draw(mask_image)

    for polygon in polygons:
        drawing.polygon(
            [tuple(point) for point in polygon],
            fill=1,
        )

    return np.asarray(mask_image, dtype=np.uint8).astype(bool)


def build_roi(
    image: Image.Image,
    settings: dict,
) -> tuple[np.ndarray, list[str]]:
    height, width = image.height, image.width
    warnings = []

    if settings["exclude_background"]:
        body = pipe_body_mask(
            image,
            settings["pipe_edge_margin_frac"],
        )
    else:
        body = np.ones((height, width), dtype=bool)

    mode = settings["weld_roi_mode"]

    if mode == "none":
        core = np.ones((height, width), dtype=bool)

    elif mode == "rails":
        core, rail_warnings = rails_roi(
            image,
            settings["weld_orientation"],
            settings["rail_search_frac"],
            settings["rail_inset_frac"],
        )
        warnings.extend(rail_warnings)

    elif mode == "bands":
        core = bands_roi(
            (height, width),
            settings["weld_bands"],
            settings["weld_orientation"],
        )

    else:
        core = polygon_roi(
            (height, width),
            settings["weld_polygons"],
        )

    if settings["roi_grow_px"] > 0:
        core = (
            distance_transform_edt(~core)
            <= settings["roi_grow_px"]
        )

    roi = core & body

    for rectangle in settings["exclude_rects"]:
        x1, y1, x2, y2 = map(int, rectangle)

        roi[
            max(0, y1):min(height, y2),
            max(0, x1):min(width, x2),
        ] = False

    if not roi.any():
        raise ValueError(
            "The weld ROI is empty. Check the ROI settings and uploaded image."
        )

    return roi, warnings


# ============================================================
# PATCH GENERATION AND CLASSIFICATION
# ============================================================

def patch_positions(
    image_width: int,
    image_height: int,
    patch_size: int,
    stride: int,
) -> list[tuple[int, int, int, int]]:
    def starts(length: int) -> list[int]:
        if length <= patch_size:
            return [0]

        positions = list(
            range(0, length - patch_size + 1, stride)
        )

        final_position = length - patch_size

        if positions[-1] != final_position:
            positions.append(final_position)

        return positions

    positions = []

    for y in starts(image_height):
        for x in starts(image_width):
            positions.append((
                x,
                y,
                x + patch_size,
                y + patch_size,
            ))

    return positions


def classify_roi_patches(
    image: Image.Image,
    roi_mask: np.ndarray,
    settings: dict,
) -> tuple[list[dict], dict]:
    """
    Use the existing model_service loader and transform.

    This deliberately performs ROI filtering before classification, rather
    than calling model_service.analyze_image(), which classifies the complete
    image without the v20 ROI filtering.
    """
    model_service.load_model()

    model = model_service.model
    transform = model_service.eval_tf
    device = model_service.device
    use_amp = bool(model_service.USE_AMP and device.type == "cuda")
    use_tta = bool(model_service.USE_TTA)

    if model is None or transform is None:
        raise RuntimeError("The SG-DINOv2 model or evaluation transform is unavailable.")

    class_names = list(model_service.CLASS_NAMES)

    if len(class_names) != 4:
        raise RuntimeError(
            f"Expected four SG-DINOv2 classes, received: {class_names}"
        )

    positions = patch_positions(
        image.width,
        image.height,
        settings["patch_size"],
        settings["stride"],
    )

    selected_patches = []
    skipped = 0

    for box in positions:
        x1, y1, x2, y2 = box
        overlap = float(
            roi_mask[y1:y2, x1:x2].mean()
        )

        if overlap < settings["min_roi_overlap"]:
            skipped += 1
            continue

        selected_patches.append({
            "box": box,
            "image": image.crop(box),
            "roi_overlap": overlap,
        })

    if not selected_patches:
        raise ValueError(
            "No patches overlap the weld ROI enough. "
            "Widen the ROI or reduce min_roi_overlap."
        )

    patch_results = []

    model.eval()

    for start in range(
        0,
        len(selected_patches),
        settings["batch_size"],
    ):
        batch = selected_patches[
            start:start + settings["batch_size"]
        ]

        tensor_batch = torch.stack([
            transform(item["image"])
            for item in batch
        ]).to(device)

        with torch.inference_mode():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                probabilities = model(tensor_batch).float().softmax(dim=1)

                if use_tta:
                    horizontal = model(
                        torch.flip(tensor_batch, dims=[3])
                    ).float().softmax(dim=1)

                    vertical = model(
                        torch.flip(tensor_batch, dims=[2])
                    ).float().softmax(dim=1)

                    probabilities = (
                        probabilities + horizontal + vertical
                    ) / 3.0

        probabilities = probabilities.detach().cpu().numpy()

        for item, probs in zip(batch, probabilities):
            class_index = int(np.argmax(probs))
            confidence = float(probs[class_index])

            patch_results.append({
                "box": item["box"],
                "class_index": class_index,
                "class": class_names[class_index],
                "confidence": confidence,
                "probabilities": [
                    float(value) for value in probs
                ],
                "roi_overlap": item["roi_overlap"],
            })

    flagged = [
        result
        for result in patch_results
        if result["class_index"] != 0
        and result["confidence"] >= settings["confidence_threshold"]
    ]

    class_counts = {
        name: sum(
            result["class"] == name
            for result in patch_results
        )
        for name in class_names
    }

    mean_probabilities = np.mean(
        np.asarray([
            result["probabilities"]
            for result in patch_results
        ], dtype=np.float32),
        axis=0,
    )

    dominant_class_index = max(
        range(len(class_names)),
        key=lambda index: class_counts[class_names[index]],
    )

    dominant_class = class_names[dominant_class_index]

    dominant_results = [
        result
        for result in patch_results
        if result["class"] == dominant_class
    ]

    dominant_confidence = (
        float(np.mean([
            result["confidence"]
            for result in dominant_results
        ]))
        if dominant_results
        else 0.0
    )

    statistics = {
        "total_possible_patches": len(positions),
        "classified_patches": len(patch_results),
        "skipped_patches": skipped,
        "flagged_patches": len(flagged),
        "class_counts": class_counts,
        "mean_probabilities": {
            name: float(mean_probabilities[index])
            for index, name in enumerate(class_names)
        },
        "dominant_class": dominant_class,
        "dominant_confidence": dominant_confidence,
        "patch_vote_ratio": (
            len(dominant_results) / len(patch_results)
        ),
        "detected_classes": sorted({
            result["class"] for result in flagged
        }),
    }

    return patch_results, statistics


# ============================================================
# GRAD-CAM AND FULL IMAGE REGION
# ============================================================

def generate_regions(
    image: Image.Image,
    roi_full: np.ndarray,
    patch_results: list[dict],
    settings: dict,
) -> dict:
    height, width = image.height, image.width

    if settings["region_mode"] == "probmap":
        probability_map = build_probability_map(
            patch_results,
            (height, width),
            patch_size=settings["patch_size"],
        )

        heatmap = probability_map
        region = (
            (heatmap >= settings["prob_level"])
            & roi_full
        )

        return {
            "heatmap": heatmap,
            "region_mask": region,
            "cam_records": [],
            "gate_vetoed": [],
            "candidate_mask": region.copy(),
        }

    model = model_service.model
    transform = model_service.eval_tf
    device = model_service.device
    class_names = list(model_service.CLASS_NAMES)

    flagged = [
        result
        for result in patch_results
        if result["class_index"] != 0
        and result["confidence"] >= settings["confidence_threshold"]
    ]

    if flagged:
        cam_candidates = flagged
    else:
        non_normal = [
            result
            for result in patch_results
            if result["class_index"] != 0
        ]

        cam_candidates = (
            [max(non_normal, key=lambda item: item["confidence"])]
            if non_normal
            else []
        )

    patch_lookup = {
        result["box"]: result
        for result in patch_results
    }

    heatmap_sum = np.zeros((height, width), dtype=np.float32)
    heatmap_count = np.zeros((height, width), dtype=np.float32)
    candidate_sum = np.zeros((height, width), dtype=np.float32)

    cam_records = []
    gate_vetoed = []

    for result in cam_candidates:
        x1, y1, x2, y2 = result["box"]
        patch_image = image.crop((x1, y1, x2, y2))

        tensor = transform(patch_image).unsqueeze(0)

        cam_output = generate_gradcam(
            model,
            tensor,
            target_class=result["class_index"],
            device=device,
        )

        cams = cam_output["cams"]

        if settings["cam_source"] not in cams:
            raise RuntimeError(
                f"Grad-CAM source {settings['cam_source']} was not generated."
            )

        roi_patch = roi_full[y1:y2, x1:x2]

        if roi_patch.shape != (224, 224):
            raise RuntimeError(
                "ROI patch dimensions do not match the model patch size."
            )

        gate = detect_dark_anomalies(
            make_patch_gray(patch_image),
            roi_patch,
            **settings["dark_gate"],
        )

        near_mask = gate["near_mask"]

        if not near_mask.any():
            gate_vetoed.append({
                "box": result["box"],
                "class": result["class"],
                "confidence": result["confidence"],
            })
            continue

        evidence = make_evidence_region(
            cams[settings["cam_source"]],
            near_mask,
            threshold=settings["region_level"],
        )

        heatmap_sum[y1:y2, x1:x2] += evidence["heatmap"]
        heatmap_count[y1:y2, x1:x2] += 1
        candidate_sum[y1:y2, x1:x2] += near_mask.astype(np.float32)

        cam_records.append({
            "box": result["box"],
            "class": result["class"],
            "confidence": result["confidence"],
        })

    heatmap = np.divide(
        heatmap_sum,
        heatmap_count,
        out=np.zeros_like(heatmap_sum),
        where=heatmap_count > 0,
    )

    if heatmap.max() > 0:
        heatmap = heatmap / (float(heatmap.max()) + 1e-8)

    candidate_mask = candidate_sum > 0

    region = (
        (heatmap >= settings["region_level"])
        & candidate_mask
        & roi_full
    )

    return {
        "heatmap": np.clip(heatmap, 0.0, 1.0),
        "region_mask": region,
        "cam_records": cam_records,
        "gate_vetoed": gate_vetoed,
        "candidate_mask": candidate_mask,
    }


# ============================================================
# VISUAL OUTPUTS
# ============================================================

def _draw_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    roi_mask: np.ndarray,
    records: list[dict],
    output_path: Path,
    warnings: list[str],
):
    from matplotlib.patches import Rectangle

    colors = {
        "WITHIN": "limegreen",
        "BORDERLINE": "orange",
        "EXCEEDS": "red",
        "UNKNOWN": "gray",
    }

    original = np.asarray(image, dtype=np.float32) / 255.0

    colored_heat = plt.get_cmap("turbo")(
        np.clip(heatmap, 0, 1)
    )[..., :3]

    alpha = (
        0.70
        * np.clip(heatmap, 0, 1)
        * (heatmap > 0).astype(np.float32)
    )[..., None]

    overlay = np.clip(
        original * (1.0 - alpha)
        + colored_heat * alpha,
        0,
        1,
    )

    figure, axes = plt.subplots(1, 2, figsize=(18, 8))

    axes[0].imshow(image)
    axes[0].set_title("Original radiograph")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(
        "SG-DINOv2 inspection overlay — candidate regions"
    )

    if not roi_mask.all():
        axes[1].contour(
            roi_mask,
            levels=[0.5],
            colors="cyan",
            linewidths=1.3,
            linestyles="--",
        )

    for record in records:
        box = record["box"]
        color = colors[record["verdict"]]

        axes[1].add_patch(
            Rectangle(
                (box["x1"], box["y1"]),
                box["x2"] - box["x1"],
                box["y2"] - box["y1"],
                linewidth=2,
                edgecolor=color,
                facecolor="none",
            )
        )

        label_text = (
            f"D{record['id']} "
            f"{record['class'] or 'Unknown'} "
            f"{record['size_mm']:.1f}mm"
        )

        axes[1].text(
            box["x1"],
            max(0, box["y1"] - 7),
            label_text,
            color="black",
            fontsize=8,
            fontweight="bold",
            bbox={
                "facecolor": color,
                "alpha": 0.9,
                "pad": 1.5,
                "edgecolor": "none",
            },
        )

    axes[1].axis("off")

    if warnings:
        figure.suptitle(
            " | ".join(warnings),
            fontsize=9,
            color="darkred",
        )

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


def _draw_location_map(
    image: Image.Image,
    roi_mask: np.ndarray,
    records: list[dict],
    settings: dict,
    scale: dict,
    output_path: Path,
):
    from matplotlib.patches import Rectangle

    width, height = image.size
    axis_length = width if settings["measure_axis"] == "x" else height
    across_length = height if settings["measure_axis"] == "x" else width

    direction = settings["direction"]
    datum = settings["datum_px"]

    if datum is None:
        datum = 0.0 if direction == 1 else float(axis_length)

    mm_per_pixel = scale["mm_per_pixel"]

    def xy(along: float, across: float):
        if settings["measure_axis"] == "x":
            return along, across
        return across, along

    colors = {
        "WITHIN": "limegreen",
        "BORDERLINE": "orange",
        "EXCEEDS": "red",
        "UNKNOWN": "gray",
    }

    figure, axis = plt.subplots(
        figsize=(15, min(12, 15 * height / max(width, 1) + 1.5))
    )

    axis.imshow(image)

    if not roi_mask.all():
        axis.contour(
            roi_mask,
            levels=[0.5],
            colors="cyan",
            linewidths=1.1,
            linestyles="--",
        )

    start_x, start_y = xy(datum, 0)
    end_x, end_y = xy(datum, across_length)

    axis.plot(
        [start_x, end_x],
        [start_y, end_y],
        color="lime",
        linewidth=2,
        linestyle="--",
    )

    for record in records:
        box = record["box"]
        color = colors[record["verdict"]]

        axis.add_patch(
            Rectangle(
                (box["x1"], box["y1"]),
                box["x2"] - box["x1"],
                box["y2"] - box["y1"],
                linewidth=2,
                edgecolor=color,
                facecolor="none",
            )
        )

        axis.text(
            box["x1"],
            max(0, box["y1"] - 6),
            f"D{record['id']} {record['class'] or 'Unknown'} "
            f"@ {record['start_mm']:.1f}-{record['end_mm']:.1f} mm",
            fontsize=7,
            color="black",
            bbox={
                "facecolor": color,
                "alpha": 0.9,
                "pad": 1.5,
                "edgecolor": "none",
            },
        )

    title = "Defect candidate locations from datum"

    if scale["is_estimate"]:
        title += "\nWARNING: estimated scale — measurements are not calibrated"

    axis.set_title(title)
    axis.axis("off")

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


# ============================================================
# CSV OUTPUT
# ============================================================

def _save_csv(
    records: list[dict],
    output_path: Path,
    scale: dict,
):
    columns = [
        "id",
        "class",
        "class_probability",
        "defect_probability",
        "start_mm",
        "end_mm",
        "centre_mm",
        "length_along_mm",
        "length_across_mm",
        "largest_dimension_mm",
        "limit_mm",
        "verdict",
        "scale_mm_per_pixel",
        "scale_is_estimate",
        "gap_to_next_mm",
        "centre_distance_to_next_mm",
        "straight_line_distance_to_next_mm",
        "pixel_x1",
        "pixel_y1",
        "pixel_x2",
        "pixel_y2",
    ]

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in records:
            box = record["box"]

            row = {
                **record,
                "largest_dimension_mm": record["size_mm"],
                "scale_mm_per_pixel": scale["mm_per_pixel"],
                "scale_is_estimate": scale["is_estimate"],
                "pixel_x1": box["rx1"],
                "pixel_y1": box["ry1"],
                "pixel_x2": box["rx2"],
                "pixel_y2": box["ry2"],
            }

            writer.writerow(row)


# ============================================================
# MAIN INSPECTION SERVICE
# ============================================================

def run_inspection(
    image_path: str | Path,
    output_dir: str | Path | None = None,
    settings_overrides: dict | None = None,
) -> dict:
    """
    Run the complete v20-inspired inspection pipeline.

    Parameters
    ----------
    image_path:
        Uploaded image path.
    output_dir:
        Optional folder for generated PNG and CSV files.
    settings_overrides:
        Optional settings dictionary. Only supplied keys override defaults.
    """
    settings = _get_settings(settings_overrides)

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Inspection image not found: {image_path}"
        )

    if output_dir is None:
        output_dir = (
            Path(__file__).resolve().parents[3]
            / "outputs"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_image = Image.open(image_path).convert("RGB")
    original_width, original_height = original_image.size

    # Pad only when the image is smaller than one model patch.
    image = original_image

    if image.width < PATCH_SIZE or image.height < PATCH_SIZE:
        from PIL import ImageOps

        image = ImageOps.pad(
            image,
            (
                max(image.width, PATCH_SIZE),
                max(image.height, PATCH_SIZE),
            ),
            method=Image.Resampling.BICUBIC,
            centering=(0, 0),
        )

    # ROI is calculated on the original image.
    roi_original, warnings = build_roi(
        original_image,
        settings,
    )

    roi_full = np.zeros(
        (image.height, image.width),
        dtype=bool,
    )

    roi_full[:original_height, :original_width] = roi_original

    roi_parts = int(label(roi_original)[1])

    # Classify only patches sufficiently overlapping the weld ROI.
    patch_results, patch_statistics = classify_roi_patches(
        image,
        roi_full,
        settings,
    )

    # Generate Grad-CAM and candidate regions.
    region_result = generate_regions(
        image,
        roi_full,
        patch_results,
        settings,
    )

    full_heatmap = region_result["heatmap"][
        :original_height,
        :original_width,
    ]

    full_region = region_result["region_mask"][
        :original_height,
        :original_width,
    ]

    full_region = (
        fast_close(
            full_region,
            settings["merge_gap"],
        )
        & roi_original
    )

    # Candidate bounding boxes.
    boxes = extract_bounding_boxes(
        full_region,
        heatmap=full_heatmap,
        min_area=settings["box_min_area"],
        padding=settings["box_padding"],
    )

    # Remove patches and probabilities from the API-facing result only
    # after measurement has used them.
    class_names = list(model_service.CLASS_NAMES)

    measurement_result = measure_defects(
        boxes=boxes,
        patch_results=patch_results,
        class_names=class_names,
        image_width=original_width,
        image_height=original_height,
        measure_axis=settings["measure_axis"],
        datum_px=settings["datum_px"],
        direction=settings["direction"],
        scale_mm_per_px=settings["scale_mm_per_px"],
        image_length_mm=settings["image_length_mm"],
        calibration=settings["calibration"],
        estimated_mm_per_px=settings["estimated_mm_per_px"],
        acceptance_limits_mm=settings["acceptance_limits_mm"],
        acceptance_tolerance_mm=settings["acceptance_tolerance_mm"],
        location_tolerance_px=settings["location_tolerance_px"],
        roi_mask=roi_original,
        circumference_mm=settings["circumference_mm"],
    )

    records = measurement_result["records"]
    scale = measurement_result["scale"]

    # Save artifacts.
    stem = image_path.stem
    artifacts = {}

    if settings["save_overlay"]:
        overlay_path = output_dir / f"{stem}_inspection_overlay.png"

        _draw_overlay(
            original_image,
            full_heatmap,
            roi_original,
            records,
            overlay_path,
            warnings,
        )

        artifacts["inspection_overlay"] = str(overlay_path)

    if settings["save_location_map"]:
        location_path = output_dir / f"{stem}_defect_location_map.png"

        _draw_location_map(
            original_image,
            roi_original,
            records,
            settings,
            scale,
            location_path,
        )

        artifacts["defect_location_map"] = str(location_path)

    if settings["save_csv"] and records:
        csv_path = output_dir / f"{stem}_defect_report.csv"

        _save_csv(
            records,
            csv_path,
            scale,
        )

        artifacts["defect_report_csv"] = str(csv_path)

    # Summary information.
    summary = {
        **patch_statistics,
        **measurement_result["summary"],
        "roi_coverage_percent": round(
            float(roi_original.mean() * 100.0),
            2,
        ),
        "roi_connected_parts": roi_parts,
        "gradcam_patches": len(region_result["cam_records"]),
        "gate_vetoed_patches": len(region_result["gate_vetoed"]),
    }

    result = {
        "image": image_path.name,
        "image_dimensions": {
            "width": original_width,
            "height": original_height,
        },
        "model": "SG-DINOv2",
        "architecture": "DINOv2 Base + LRPB + RSDG",
        "inspection_version": "v20-inspired",

        "prediction": patch_statistics["dominant_class"],
        "confidence": patch_statistics["dominant_confidence"],
        "patch_vote_ratio": patch_statistics["patch_vote_ratio"],

        "patch_settings": {
            "patch_size": settings["patch_size"],
            "stride": settings["stride"],
            "batch_size": settings["batch_size"],
            "confidence_threshold": settings["confidence_threshold"],
            "total_possible_patches": patch_statistics["total_possible_patches"],
            "classified_patches": patch_statistics["classified_patches"],
            "skipped_patches": patch_statistics["skipped_patches"],
        },

        "patch_class_counts": patch_statistics["class_counts"],
        "mean_probabilities": patch_statistics["mean_probabilities"],
        "detected_classes_above_threshold": patch_statistics["detected_classes"],

        "roi": {
            "mode": settings["weld_roi_mode"],
            "orientation": settings["weld_orientation"],
            "coverage_percent": summary["roi_coverage_percent"],
            "connected_parts": roi_parts,
        },

        "region_settings": {
            "mode": settings["region_mode"],
            "cam_source": settings["cam_source"],
            "region_level": settings["region_level"],
            "dark_gate": settings["dark_gate"],
        },

        "summary": summary,
        "defects": records,
        "scale": scale,
        "measurement_settings": measurement_result["measurement_settings"],
        "measurement_warning": measurement_result["measurement_warning"],

        "warnings": warnings + [
            "Candidate regions are generated using classification, Grad-CAM "
            "and image-processing gates. They are not validated defect boundaries.",
            "Bounding-box dimensions are not guaranteed to equal true physical defect dimensions.",
            "Acceptance limits are user-configured values, not an automated API 1104 "
            "or ASME B31.8 code compliance determination.",
            "A qualified welding/inspection engineer must verify findings and make "
            "all final acceptance decisions.",
        ],

        "artifacts": artifacts,
        "device": str(model_service.device),
    }

    # Return JSON-safe output. The full heatmap and ROI mask are not returned
    # because they are large arrays; their visual artifacts are saved instead.
    return _json_safe(result)
