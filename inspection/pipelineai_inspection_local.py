# ================================================================
# PIPELINEAI — SG-DINOv2 FULL RADIOGRAPH INSPECTION
# v20 = v19 + mm output (estimated scale unless you set a real one)
#       + class-by-overlap + size check against YOUR limits
# Windows/local version. Run after model_loader.py using:
# %run -i "D:/PipelineAI/inspection/pipelineai_inspection_local.py"
# Uses existing notebook objects: model, eval_tf, CLASS_NAMES, (USE_TTA, USE_AMP)
# ================================================================

import os, csv, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw
from scipy.ndimage import (gaussian_filter, gaussian_filter1d, binary_closing,
                           binary_dilation, binary_opening, binary_fill_holes,
                           distance_transform_edt, label)
from scipy.signal import find_peaks
from matplotlib.patches import Rectangle

# The model loader must be run in this notebook before this inspection script.
required_objects = ("model", "eval_tf", "CLASS_NAMES")
missing_objects = [name for name in required_objects if name not in globals()]
if missing_objects:
    raise RuntimeError(
        "Missing notebook objects: " + ", ".join(missing_objects) +
        ". Run model_loader.py first, then run this inspection script with %run -i."
    )

# ---------------- 1. SETTINGS ----------------
PATCH_SIZE, STRIDE, BATCH_SIZE = 224, 112, 4  # smaller batch is safer on CPU/8 GB RAM
CONFIDENCE_THRESHOLD = 0.65
CAM_SOURCE = "multi"              # "cam10" | "cam11" | "multi"

# ---- Region source ----
REGION_MODE = "gradcam"           # "gradcam": heat over defects only | "probmap": whole-area map
REGION_LEVEL = 0.40
PROB_LEVEL = 0.50

# ---- Local Windows input / output ----
# Put your test image in D:\PipelineAI\test_images and change this filename.
IMAGE_PATH = Path(r"D:\PipelineAI\radiographs\ahooo.jfif")
OUTPUT_DIR = Path(r"D:\PipelineAI\outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Preview ----
PREVIEW_ROI_ONLY = False

# ---- ROI ----
WELD_ROI_MODE = "rails"           # "rails" | "bands" | "polygon" | "none"
WELD_ORIENTATION = "horizontal"   # pipe/weld axis runs left-right ("horizontal") or top-bottom ("vertical")
RAIL_SEARCH_FRAC = 0.40
RAIL_INSET_FRAC = 0.01
WELD_BANDS = [(0.10, 0.92)]
WELD_POLYGONS = None
ROI_GROW_PX = 0
EXCLUDE_RECTS = []                # [(x1, y1, x2, y2), ...]
EXCLUDE_BACKGROUND = True
PIPE_EDGE_MARGIN_FRAC = 0.04
MIN_ROI_OVERLAP = 0.50

# ---- Dark-anomaly gate ----
GATE = dict(z_seed=4.0, z_grow=2.0, min_area=80, close_r=3, tol_px=7, border=4)

# ---- Boxes ----
BOX_MIN_AREA = 80
BOX_PADDING = 5
MERGE_GAP = 3

# ---- REFERENCE ("0") ----
MEASURE_AXIS = "x"                # distance along the weld: image "x" (left-right) or "y" (top-bottom)
DATUM_PX = None                   # pixel position of the engineer's "0" mark; None = image start edge
DIRECTION = +1                    # +1: distance grows toward larger pixel values; -1: the opposite

# ---- SCALE: the REAL size of one pixel. Set ONE of these; otherwise the ESTIMATE below is used ----
SCALE_MM_PER_PX = None            # e.g. 0.12
IMAGE_LENGTH_MM = None            # real length (mm) the whole image covers along MEASURE_AXIS
CALIB = None                      # (pixel_length, real_mm) of a known feature, e.g. (850, 100)
ESTIMATED_MM_PER_PX = 0.25        # PLACEHOLDER GUESS, used only if none of the three above is set
CIRCUMFERENCE_MM = None           # optional: pipe circumference (mm) -> clock position of each defect

# ---- ACCEPTANCE LIMITS (largest dimension of one indication, mm) ----
ACCEPT_LIMITS_MM = {
    "Porosity": 25.0,             # your limit
    "Lack of Penetration": 20.0,  # your limit
    "Crack": 0.0,                 # 0 = any crack unacceptable (my assumption: confirm with your code)
}
ACCEPT_TOL_MM = None              # None = automatic (2 x LOC_TOLERANCE_PX x scale): sizes this close to a limit = BORDERLINE
LOC_TOLERANCE_PX = 14             # box-edge uncertainty in pixels (one Grad-CAM token)

SAVE_CSV = True

# ---- Diagnostics ----
PRINT_TOP_PATCHES = 10
SHOW_CLASSIFIER_ONLY_BOXES = False

device = next(model.parameters()).device
USE_AMP_LOCAL = globals().get("USE_AMP", False) and device.type == "cuda"
USE_TTA_LOCAL = globals().get("USE_TTA", False)
assert REGION_MODE in ("probmap", "gradcam")
assert CAM_SOURCE in ("cam10", "cam11", "multi")
assert WELD_ROI_MODE in ("rails", "bands", "polygon", "none")
assert WELD_ORIENTATION in ("horizontal", "vertical")
assert MEASURE_AXIS in ("x", "y")
assert DIRECTION in (1, -1)
model.eval()
print("Device:", device, "| mode:", REGION_MODE, "| CAM:", CAM_SOURCE, "| TTA:", USE_TTA_LOCAL, "| ROI:", WELD_ROI_MODE)

# ---------------- 2. LOAD LOCAL IMAGE ----------------
if not IMAGE_PATH.is_file():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}\n"
        "Edit IMAGE_PATH in the settings section and enter the full path to your image."
    )

filename = IMAGE_PATH.name
original_image = Image.open(IMAGE_PATH).convert("RGB")
original_width, original_height = original_image.size
print("Image:", IMAGE_PATH)
print("Image dimensions:", original_width, "x", original_height)

image = original_image
if image.width < PATCH_SIZE or image.height < PATCH_SIZE:
    image = ImageOps.pad(image, (max(image.width, PATCH_SIZE), max(image.height, PATCH_SIZE)),
                         method=Image.Resampling.BICUBIC, centering=(0, 0))

# ---------------- 3. ROI ----------------
def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r

def fast_close(mask, r):
    if r <= 0 or not mask.any():
        return mask.copy()
    pad = r + 2
    m = np.pad(mask, pad, mode="constant")
    dil = (distance_transform_edt(~m) <= r)[pad:-pad, pad:-pad]
    dp = np.pad(dil, pad, mode="edge")
    if dp.all():
        return np.ones_like(mask)
    return (distance_transform_edt(dp) > r)[pad:-pad, pad:-pad]

def pipe_body_mask(img, margin_frac):
    g = gaussian_filter(np.asarray(img.convert("L"), dtype=np.float32) / 255.0, 3)
    thr = 0.35 * np.percentile(g, 95)
    m = binary_opening(g > thr, structure=disk(3))
    lab, n = label(m)
    if n == 0:
        return np.ones(g.shape, dtype=bool)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m = binary_fill_holes(lab == sizes.argmax())
    return distance_transform_edt(m) > margin_frac * min(m.shape)

def rails_roi(img, orientation):
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    body = pipe_body_mask(img, 0.0)
    if orientation == "vertical":
        g, body = g.T, body.T
    H, W = g.shape
    rows = np.where(body.sum(1) > 0.5 * W)[0]
    if len(rows) < 20:
        raise ValueError("rails mode: could not find the pipe body. Use 'bands' or 'polygon' mode.")
    b0, b1 = int(rows.min()), int(rows.max())
    span = b1 - b0
    prof = np.zeros(H, dtype=np.float32)
    for y in range(b0, b1 + 1):
        if body[y].any():
            prof[y] = np.median(g[y][body[y]])
    prof = gaussian_filter1d(prof, max(1.5, span / 300))
    peaks, props = find_peaks(prof[b0:b1 + 1], prominence=0.03)
    peaks = peaks + b0
    prom = props["prominences"]
    top = [(p, q) for p, q in zip(peaks, prom) if p < b0 + RAIL_SEARCH_FRAC * span]
    bot = [(p, q) for p, q in zip(peaks, prom) if p > b1 - RAIL_SEARCH_FRAC * span]
    y1 = y2 = None
    if top and bot:
        y1 = int(max(top, key=lambda t: t[1])[0])
        y2 = int(max(bot, key=lambda t: t[1])[0])
        if y2 - y1 < 0.3 * span:
            y1 = y2 = None
    if y1 is None:
        y1, y2 = b0 + int(0.10 * span), b1 - int(0.10 * span)
        print("WARNING: two bright rails not found; using the central 80% of the pipe. Check the preview.")
    else:
        print(f"Rails found at {y1} and {y2} (of pipe rows {b0}-{b1})")
    inset = int(RAIL_INSET_FRAC * span)
    m = np.zeros((H, W), dtype=bool)
    m[y1 + inset:y2 - inset, :] = True
    return m.T if orientation == "vertical" else m

def bands_roi(shape, bands, orientation):
    H, W = shape
    m = np.zeros((H, W), dtype=bool)
    for f0, f1 in bands:
        if orientation == "horizontal":
            m[int(f0 * H):int(f1 * H), :] = True
        else:
            m[:, int(f0 * W):int(f1 * W)] = True
    return m

def polygons_roi(shape, polygons):
    H, W = shape
    if not polygons:
        raise ValueError("polygon mode needs WELD_POLYGONS = [[(x,y), ...], ...].")
    pm = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(pm)
    for poly in polygons:
        d.polygon([tuple(p) for p in poly], fill=1)
    return np.asarray(pm, dtype=bool)

def build_roi(img):
    H, W = img.height, img.width
    body = pipe_body_mask(img, PIPE_EDGE_MARGIN_FRAC) if EXCLUDE_BACKGROUND else np.ones((H, W), bool)
    if WELD_ROI_MODE == "none":
        core = np.ones((H, W), dtype=bool)
    elif WELD_ROI_MODE == "rails":
        core = rails_roi(img, WELD_ORIENTATION)
    elif WELD_ROI_MODE == "bands":
        core = bands_roi((H, W), WELD_BANDS, WELD_ORIENTATION)
    else:
        core = polygons_roi((H, W), WELD_POLYGONS)
    if ROI_GROW_PX > 0:
        core = distance_transform_edt(~core) <= ROI_GROW_PX
    roi = core & body
    for (x1, y1, x2, y2) in EXCLUDE_RECTS:
        roi[max(0, y1):y2, max(0, x1):x2] = False
    return roi

roi_orig = build_roi(original_image)
assert roi_orig.any(), "ROI is empty - widen the bands / use another mode / reduce PIPE_EDGE_MARGIN_FRAC."
roi_full = np.zeros((image.height, image.width), dtype=bool)
roi_full[:original_height, :original_width] = roi_orig
n_roi_parts = label(roi_orig)[1]
print(f"ROI covers {roi_orig.mean() * 100:.1f}% of the image in {n_roi_parts} separate part(s)")

if PREVIEW_ROI_ONLY:
    plt.figure(figsize=(14, 6))
    plt.imshow(original_image)
    plt.contour(roi_orig, levels=[0.5], colors="cyan", linewidths=2, linestyles="--")
    plt.title(f"ROI preview ({filename}): heat/boxes can only appear INSIDE the cyan outline")
    plt.axis("off"); plt.show()
    raise SystemExit("ROI preview only. Set PREVIEW_ROI_ONLY = False to run the model.")

# ---------------- 4. PATCHES (ROI only) ----------------
def positions(length):
    if length <= PATCH_SIZE: return [0]
    r = list(range(0, length - PATCH_SIZE + 1, STRIDE))
    if r[-1] != length - PATCH_SIZE: r.append(length - PATCH_SIZE)
    return r

patches, skipped = [], 0
for y in positions(image.height):
    for x in positions(image.width):
        box = (x, y, x + PATCH_SIZE, y + PATCH_SIZE)
        if roi_full[y:y + PATCH_SIZE, x:x + PATCH_SIZE].mean() < MIN_ROI_OVERLAP:
            skipped += 1
            continue
        patches.append({"image": image.crop(box), "box": box})
patch_by_box = {p["box"]: p["image"] for p in patches}
print(f"Patches classified: {len(patches)} | skipped (outside ROI): {skipped}")
if not patches:
    raise ValueError("No patch overlaps the ROI enough. Widen the ROI or lower MIN_ROI_OVERLAP.")

# ---------------- 5. CLASSIFY ----------------
patch_results = []
for s in range(0, len(patches), BATCH_SIZE):
    batch = patches[s:s + BATCH_SIZE]
    x = torch.stack([eval_tf(p["image"]) for p in batch]).to(device)
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP_LOCAL):
            probs = model(x).float().softmax(dim=1)
            if USE_TTA_LOCAL:
                h = model(torch.flip(x, [3])).float().softmax(dim=1)
                v = model(torch.flip(x, [2])).float().softmax(dim=1)
                probs = (probs + h + v) / 3
    for p, pr in zip(batch, probs.cpu().numpy()):
        ci = int(np.argmax(pr))
        patch_results.append({"box": p["box"], "class_index": ci, "class": CLASS_NAMES[ci],
                              "confidence": float(pr[ci]), "probabilities": pr})

defect_patches = [p for p in patch_results if p["class_index"] != 0
                  and p["confidence"] >= CONFIDENCE_THRESHOLD]
detected_classes = sorted(set(p["class"] for p in defect_patches))
print("Detected defect classes:", detected_classes, "| flagged patches:", len(defect_patches))

if PRINT_TOP_PATCHES:
    print(f"\nTOP {PRINT_TOP_PATCHES} PATCHES BY DEFECT PROBABILITY (1 - P(No Defect)):")
    short = [n[:5] for n in CLASS_NAMES]
    top_p = sorted(patch_results, key=lambda r: -(1.0 - float(r["probabilities"][0])))[:PRINT_TOP_PATCHES]
    for r in top_p:
        b, pr = r["box"], r["probabilities"]
        txt = " ".join(f"{short[i]}={pr[i]:.2f}" for i in range(len(CLASS_NAMES)))
        print(f"  x={b[0]:>5}-{b[2]:<5} y={b[1]:>4}-{b[3]:<4} | {r['class']:<20} {r['confidence']*100:5.1f}% | {txt}")
class_counts = {n: sum(r["class"] == n for r in patch_results) for n in CLASS_NAMES}
print("\nPredicted class counts over all patches:", class_counts)

# ---------------- 6. GRAD-CAM ----------------
def _attn_of(output):
    if (isinstance(output, (tuple, list)) and len(output) >= 2
            and torch.is_tensor(output[1]) and output[1].dim() >= 3):
        return output[1]
    return None

def attribute(x, target=None):
    model.eval(); model.zero_grad(set_to_none=True)
    x = x.to(device).float().detach().clone().requires_grad_(True)
    store = {10: None, 11: None}
    def make_hook(b):
        def hook(m, i, o):
            a = _attn_of(o)
            if a is not None and a.requires_grad:
                a.retain_grad(); store[b] = a
        return hook
    handles = [model.backbone.encoder.layer[b].attention.register_forward_hook(make_hook(b))
               for b in (10, 11)]
    try:
        with torch.enable_grad():
            out = model.backbone(pixel_values=x)
            logits = model.head(out.last_hidden_state[:, 0, :])
            probabilities = logits.softmax(-1).detach().cpu().numpy()[0]
            predicted = int(logits.argmax(-1).item())
            t = predicted if target is None else int(target)
            logits[0, t].backward()
        cams = {}
        for b in (10, 11):
            a = store[b]
            if a is None or a.grad is None:
                raise RuntimeError(f"Attention gradients unavailable for block {b}.")
            cam = torch.relu(a.detach()[0, :, 0, 1:] * a.grad.detach()[0, :, 0, 1:]).sum(0)
            cams[f"cam{b}"] = cam.float().cpu().numpy().reshape(16, 16)
        c10 = cams["cam10"] / (cams["cam10"].max() + 1e-8)
        c11 = cams["cam11"] / (cams["cam11"].max() + 1e-8)
        cams["multi"] = c10 + c11
        return cams, predicted, probabilities
    finally:
        for h in handles: h.remove()
        model.zero_grad(set_to_none=True)

def up(cam16, sigma=0.7):
    cam = gaussian_filter(cam16.astype(np.float32), sigma)
    t = torch.from_numpy(cam)[None, None]
    return F.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False)[0, 0].clamp(min=0).numpy()

# ---------------- 7. GATE + PROB MAP ----------------
def gray_of(img):
    return np.asarray(img.convert("L").resize((224, 224)), dtype=np.float32) / 255.0

def defect_gate(gray, roi, z_seed=4.0, z_grow=2.0, min_area=80, close_r=3, tol_px=7, border=4):
    diff = gaussian_filter(gray, 20.0) - gaussian_filter(gray, 2.0)
    vals = diff[roi] if roi.sum() > 200 else diff.ravel()
    med = np.median(vals)
    sig = 1.4826 * np.median(np.abs(vals - med)) + 1e-6
    z = (diff - med) / sig
    z[~roi] = -10
    if border > 0:
        z[:border, :] = z[-border:, :] = -10
        z[:, :border] = z[:, -border:] = -10
    comps, n = label(z > z_grow)
    keep = np.zeros(z.shape, dtype=bool)
    for i in range(1, n + 1):
        c = comps == i
        if c.sum() >= min_area and z[c].max() >= z_seed:
            keep |= c
    if keep.any():
        keep = binary_closing(keep, structure=disk(close_r)) & roi
        near = binary_dilation(keep, structure=disk(tol_px)) & roi
    else:
        near = keep.copy()
    return keep, near

def evidence_region(cam16, near, level):
    raw = up(cam16); raw = raw / (raw.max() + 1e-8)
    if not near.any():
        return raw, np.zeros_like(raw), np.zeros_like(near)
    heat = raw * gaussian_filter(near.astype(np.float32), 2.0)
    heat = heat / (heat.max() + 1e-8)
    return raw, heat, heat >= level

_w1d = np.hanning(PATCH_SIZE + 2)[1:-1].astype(np.float32)
PATCH_WEIGHT = np.outer(_w1d, _w1d)

def defect_probability_map(results, padded_shape):
    H, W = padded_shape
    acc = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    for r in results:
        x1, y1, x2, y2 = r["box"]
        acc[y1:y2, x1:x2] += PATCH_WEIGHT * (1.0 - float(r["probabilities"][0]))
        wsum[y1:y2, x1:x2] += PATCH_WEIGHT
    return np.divide(acc, wsum, out=np.zeros_like(acc), where=wsum > 1e-6)

# ---------------- 8. GRAD-CAM ON FLAGGED PATCHES ----------------
heatmap_sum = np.zeros((image.height, image.width), dtype=np.float32)
heatmap_count = np.zeros_like(heatmap_sum)
candidate_sum = np.zeros_like(heatmap_sum)
cam_records, gate_vetoed = [], []

if REGION_MODE == "gradcam":
    if defect_patches:
        cam_candidates = defect_patches
    else:
        non_normal = [p for p in patch_results if p["class_index"] != 0]
        cam_candidates = [max(non_normal, key=lambda p: p["confidence"])] if non_normal else []
        print("\nNo patch passed the threshold; inspecting the strongest non-'No Defect' patch only."
              if cam_candidates else "\nEvery patch was classified 'No Defect' - no Grad-CAM to run.")
    print("\nGenerating Grad-CAM (ROI-restricted)...")
    for n, r in enumerate(cam_candidates, 1):
        x1, y1, x2, y2 = r["box"]
        patch_img = patch_by_box[r["box"]]
        cams, _, _ = attribute(eval_tf(patch_img).unsqueeze(0), target=r["class_index"])
        roi_patch = roi_full[y1:y2, x1:x2]
        if roi_patch.shape != (224, 224):
            roi_patch = np.asarray(Image.fromarray(roi_patch.astype(np.uint8) * 255)
                                   .resize((224, 224), Image.NEAREST)) > 0
        keep, near = defect_gate(gray_of(patch_img), roi_patch, **GATE)
        if not near.any():
            gate_vetoed.append(r)
            continue
        _, heat, region = evidence_region(cams[CAM_SOURCE], near, REGION_LEVEL)
        heatmap_sum[y1:y2, x1:x2] += heat
        heatmap_count[y1:y2, x1:x2] += 1
        candidate_sum[y1:y2, x1:x2] += near.astype(np.float32)
        cam_records.append({"class": r["class"], "confidence": r["confidence"], "box": r["box"]})
    print(f"Grad-CAM done: {len(cam_records)} patches with dark-anomaly candidates, "
          f"{len(gate_vetoed)} flagged patches with none")

# ---------------- 9. FULL-IMAGE HEATMAP + REGION ----------------
if REGION_MODE == "probmap":
    prob_map = defect_probability_map(patch_results, (image.height, image.width))
    full_heat = np.clip(prob_map[:original_height, :original_width], 0, 1)
    full_region = (full_heat >= PROB_LEVEL) & roi_orig
else:
    full_heat = np.divide(heatmap_sum, heatmap_count, out=np.zeros_like(heatmap_sum), where=heatmap_count > 0)
    full_candidate = (candidate_sum > 0)[:original_height, :original_width]
    full_heat = full_heat[:original_height, :original_width]
    if full_heat.max() > 0:
        full_heat = full_heat / (full_heat.max() + 1e-8)
    full_heat = np.clip(full_heat, 0, 1)
    full_region = (full_heat >= REGION_LEVEL) & full_candidate & roi_orig

full_region = fast_close(full_region, MERGE_GAP) & roi_orig

# ---------------- 10. BOXES ----------------
comps, ncomp = label(full_region)
bounding_boxes = []
for i in range(1, ncomp + 1):
    c = comps == i
    area = int(c.sum())
    if area < BOX_MIN_AREA:
        continue
    ys, xs = np.where(c)
    bounding_boxes.append({
        "x1": max(0, int(xs.min()) - BOX_PADDING), "y1": max(0, int(ys.min()) - BOX_PADDING),
        "x2": min(original_width, int(xs.max()) + BOX_PADDING + 1),
        "y2": min(original_height, int(ys.max()) + BOX_PADDING + 1),
        "rx1": int(xs.min()), "ry1": int(ys.min()), "rx2": int(xs.max()) + 1, "ry2": int(ys.max()) + 1,  # unpadded extent
        "area": area, "score": float(full_heat[c].mean())})

def class_for_box(b):
    """Vote of every classified patch overlapping the region, weighted by overlap area.
    Returns (defect class, its mean probability, mean P(any defect))."""
    acc = np.zeros(len(CLASS_NAMES), dtype=np.float64); tot = 0.0
    for r in patch_results:
        px1, py1, px2, py2 = r["box"]
        ix = max(0, min(b["rx2"], px2) - max(b["rx1"], px1))
        iy = max(0, min(b["ry2"], py2) - max(b["ry1"], py1))
        ov = float(ix * iy)
        if ov > 0:
            acc += ov * np.asarray(r["probabilities"], dtype=np.float64); tot += ov
    if tot == 0:
        return None, 0.0, 0.0
    mean = acc / tot
    k_ = 1 + int(np.argmax(mean[1:]))                # most likely DEFECT class (index 0 = No Defect)
    return CLASS_NAMES[k_], float(mean[k_]), float(1.0 - mean[0])

# ---------------- 10b. LOCATIONS, SIZES (mm) AND ACCEPTANCE CHECK ----------------
axis_len = original_width if MEASURE_AXIS == "x" else original_height
across_len = original_height if MEASURE_AXIS == "x" else original_width
datum = (0.0 if DIRECTION == 1 else float(axis_len)) if DATUM_PX is None else float(DATUM_PX)

def resolve_scale():
    if SCALE_MM_PER_PX:
        return float(SCALE_MM_PER_PX), "SCALE_MM_PER_PX", False
    if IMAGE_LENGTH_MM:
        return float(IMAGE_LENGTH_MM) / axis_len, "IMAGE_LENGTH_MM", False
    if CALIB:
        return float(CALIB[1]) / float(CALIB[0]), "CALIB", False
    return float(ESTIMATED_MM_PER_PX), "ESTIMATED placeholder", True

k, scale_source, SCALE_IS_ESTIMATE = resolve_scale()
unit = "mm"
EST_TAG = "  [ESTIMATED SCALE - NOT CALIBRATED]" if SCALE_IS_ESTIMATE else ""
tol_mm = float(ACCEPT_TOL_MM) if ACCEPT_TOL_MM is not None else 2.0 * LOC_TOLERANCE_PX * k
SHORT = {"Lack of Penetration": "LOP", "Porosity": "Por", "Crack": "Crack"}
VCOL = {"WITHIN": "limegreen", "BORDERLINE": "orange", "EXCEEDS": "red", "UNKNOWN": "gray"}

def fm(v_px):
    return f"{v_px * k:.1f} mm"

def xy(along, across):
    return (along, across) if MEASURE_AXIS == "x" else (across, along)

def roi_centre_across(lo, hi):
    lo, hi = int(max(0, lo)), int(min(axis_len, hi))
    sub = roi_orig[:, lo:hi] if MEASURE_AXIS == "x" else roi_orig[lo:hi, :]
    idx = np.where(sub)[0] if MEASURE_AXIS == "x" else np.where(sub)[1]
    return float(idx.mean()) if idx.size else float(across_len / 2)

def side_text(off_px):
    if abs(off_px) < 0.03 * across_len:
        return "on the centreline of the analysed band"
    if MEASURE_AXIS == "x":
        return f"{fm(abs(off_px))} {'above' if off_px < 0 else 'below'} the centreline"
    return f"{fm(abs(off_px))} {'left of' if off_px < 0 else 'right of'} the centreline"

def clock_text(centre_px):
    if not CIRCUMFERENCE_MM:
        return ""
    deg = ((centre_px * k) / float(CIRCUMFERENCE_MM) * 360.0) % 360.0
    h = deg / 30.0
    hh = int(h) % 12 or 12
    mm_ = int(round((h - int(h)) * 60))
    if mm_ == 60:
        hh, mm_ = (hh % 12) + 1, 0
    return f"{deg:.0f} deg / about {hh}:{mm_:02d} o'clock (datum = 12:00)"

def verdict_for(cls, size_mm):
    if cls is None or cls not in ACCEPT_LIMITS_MM:
        return "UNKNOWN", "no limit defined for this class"
    lim = ACCEPT_LIMITS_MM[cls]
    if lim <= 0:
        return "EXCEEDS", "no indication of this type is allowed"
    if size_mm > lim + tol_mm:
        return "EXCEEDS", f"{size_mm:.1f} mm > limit {lim:g} mm"
    if size_mm <= lim - tol_mm:
        return "WITHIN", f"{size_mm:.1f} mm <= limit {lim:g} mm"
    return "BORDERLINE", f"{size_mm:.1f} mm is within ±{tol_mm:.1f} mm of the {lim:g} mm limit - verify on the film"

records = []
for b in bounding_boxes:
    if MEASURE_AXIS == "x":
        a_lo, a_hi, c_lo, c_hi = b["rx1"], b["rx2"], b["ry1"], b["ry2"]
    else:
        a_lo, a_hi, c_lo, c_hi = b["ry1"], b["ry2"], b["rx1"], b["rx2"]
    d1, d2 = DIRECTION * (a_lo - datum), DIRECTION * (a_hi - datum)
    start, end = min(d1, d2), max(d1, d2)
    near_px, far_px = (a_lo, a_hi) if DIRECTION == 1 else (a_hi, a_lo)
    c_cen = (c_lo + c_hi) / 2
    cls, cls_p, def_p = class_for_box(b)
    along_px, across_px = end - start, c_hi - c_lo
    size_mm = max(along_px, across_px) * k
    verdict, why = verdict_for(cls, size_mm)
    records.append(dict(
        box=b, cls=cls, cls_p=cls_p, def_p=def_p, start=start, end=end, length=along_px,
        centre=(start + end) / 2, near_px=near_px, far_px=far_px, a_cen_px=(a_lo + a_hi) / 2,
        across_ext=across_px, across_cen=c_cen, offset=c_cen - roi_centre_across(a_lo, a_hi),
        score=b["score"], size_mm=size_mm, verdict=verdict, why=why,
        gap_edge=None, gap_centre=None, gap_line=None))
records.sort(key=lambda r: r["start"])
for i, r in enumerate(records, 1):
    r["id"] = i
for i, r in enumerate(records[:-1]):
    nxt = records[i + 1]
    r["gap_edge"] = max(0.0, nxt["start"] - r["end"])
    r["gap_centre"] = nxt["centre"] - r["centre"]
    r["gap_line"] = math.hypot(nxt["a_cen_px"] - r["a_cen_px"], nxt["across_cen"] - r["across_cen"])

def label_of(r):
    return f"D{r['id']} {SHORT.get(r['cls'], '?')} {r['size_mm']:.0f}mm"

# ---------------- 11. OVERLAY ----------------
orig_arr = np.asarray(original_image, dtype=np.float32) / 255.0
colored = plt.get_cmap("turbo")(full_heat)[..., :3]
alpha = (0.70 * full_heat * full_region.astype(np.float32))[..., None]
overlay = np.clip(orig_arr * (1 - alpha) + colored * alpha, 0, 1)
assert orig_arr.shape == overlay.shape

# ---------------- 12. DISPLAY (1) heat + boxes coloured by verdict ----------------
fig, ax = plt.subplots(1, 2, figsize=(20, 9))
ax[0].imshow(original_image); ax[0].set_title(f"Original: {filename}", fontsize=13); ax[0].axis("off")
ax[1].imshow(overlay)
ax[1].set_title("SG-DINOv2 v20 — box colour: green within limit | orange borderline | red exceeds | grey unknown"
                + ("\nSCALE ESTIMATED (not calibrated)" if SCALE_IS_ESTIMATE else ""), fontsize=11)
if not roi_orig.all():
    ax[1].contour(roi_orig, levels=[0.5], colors="cyan", linewidths=1.5, linestyles="--")
for r in records:
    b = r["box"]; col = VCOL[r["verdict"]]
    ax[1].add_patch(Rectangle((b["x1"], b["y1"]), b["x2"] - b["x1"], b["y2"] - b["y1"],
                              linewidth=2, edgecolor=col, facecolor="none"))
    ax[1].text(b["x1"], max(0, b["y1"] - 7), label_of(r), color="black", fontsize=8, fontweight="bold",
               bbox=dict(facecolor=col, alpha=0.9, pad=1.5, edgecolor="none"))
if REGION_MODE == "gradcam" and SHOW_CLASSIFIER_ONLY_BOXES:
    for r in gate_vetoed:
        x1, y1, x2, y2 = r["box"]
        x2, y2 = min(x2, original_width), min(y2, original_height)
        ax[1].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.0, edgecolor="orange",
                                  facecolor="none", linestyle="--"))
ax[1].axis("off")
plt.tight_layout(); plt.savefig(OUTPUT_DIR / f"{Path(filename).stem}_inspection_overlay.png", dpi=180, bbox_inches="tight"); plt.show()

# ---------------- 12b. DISPLAY (2) location map: datum, ruler in mm, gaps ----------------
def nice_step(span, target=10):
    raw = span / target
    for s in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000, 10000):
        if s >= raw:
            return s
    return raw

fig2, ax2 = plt.subplots(figsize=(16, min(12, 16 * original_height / original_width + 1.5)))
ax2.imshow(original_image)
if not roi_orig.all():
    ax2.contour(roi_orig, levels=[0.5], colors="cyan", linewidths=1.2, linestyles="--")
x0, y0 = xy(datum, 0); x1_, y1_ = xy(datum, across_len)
ax2.plot([x0, x1_], [y0, y1_], color="lime", lw=2.2, ls="--")
tx, ty = xy(datum, across_len * 0.5)
ax2.text(tx, ty, "0 = DATUM", color="black", fontsize=10, fontweight="bold",
         rotation=90 if MEASURE_AXIS == "x" else 0, ha="center", va="center",
         bbox=dict(facecolor="lime", alpha=0.9, pad=2))

d_a = DIRECTION * (0 - datum) * k
d_b = DIRECTION * (axis_len - datum) * k
dlo, dhi = sorted([d_a, d_b])
step = nice_step(dhi - dlo)
tick_len = 0.025 * across_len
t = math.ceil(dlo / step) * step
while t <= dhi + 1e-9:
    p = datum + DIRECTION * (t / k)
    xa, ya = xy(p, 0); xb, yb = xy(p, tick_len)
    ax2.plot([xa, xb], [ya, yb], color="yellow", lw=1.4)
    xt, yt = xy(p, tick_len * 1.3)
    ax2.text(xt, yt, f"{t:g}", color="black", fontsize=7,
             ha="center" if MEASURE_AXIS == "x" else "left",
             va="top" if MEASURE_AXIS == "x" else "center",
             bbox=dict(facecolor="yellow", alpha=0.85, pad=1, edgecolor="none"))
    t += step
xr, yr = xy(axis_len * 0.5, tick_len * 3.2)
ax2.text(xr, yr, "distance from datum (mm)" + (" - ESTIMATED SCALE" if SCALE_IS_ESTIMATE else ""),
         color="black", fontsize=8, ha="center", va="top",
         bbox=dict(facecolor="yellow", alpha=0.85, pad=1, edgecolor="none"))

def draw_dim(p_from, p_to, a_pos, text):
    (xa, ya), (xb, yb) = xy(p_from, a_pos), xy(p_to, a_pos)
    ax2.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="<->", color="deepskyblue", lw=1.8))
    xm, ym = xy((p_from + p_to) / 2, a_pos)
    ax2.text(xm, ym, text, color="black", fontsize=8, ha="center", va="bottom" if MEASURE_AXIS == "x" else "center",
             bbox=dict(facecolor="deepskyblue", alpha=0.85, pad=1.5, edgecolor="none"))

for r in records:
    b = r["box"]; col = VCOL[r["verdict"]]
    ax2.add_patch(Rectangle((b["x1"], b["y1"]), b["x2"] - b["x1"], b["y2"] - b["y1"],
                            linewidth=2, edgecolor=col, facecolor="none"))
    ax2.text(b["x1"], max(0, b["y1"] - 6), f"{label_of(r)} @ {r['start'] * k:.0f}-{r['end'] * k:.0f}",
             color="black", fontsize=7.5, fontweight="bold", va="bottom",
             bbox=dict(facecolor=col, alpha=0.9, pad=1.5, edgecolor="none"))
if records:
    draw_dim(datum, records[0]["near_px"], across_len * 0.94, f"0 → D1: {fm(abs(records[0]['start']))}")
    for i, r in enumerate(records[:-1]):
        nxt = records[i + 1]
        if r["gap_edge"] and r["gap_edge"] > 0:
            draw_dim(r["far_px"], nxt["near_px"], across_len * (0.88 - 0.05 * (i % 3)),
                     f"D{r['id']}→D{nxt['id']}: {fm(r['gap_edge'])}")
ax2.set_title(f"Defect locations and sizes (mm) from datum 0 — {filename}"
              + ("\nSCALE IS AN ESTIMATE: do not use these numbers for acceptance" if SCALE_IS_ESTIMATE else ""), fontsize=12)
ax2.axis("off")
plt.tight_layout(); plt.savefig(OUTPUT_DIR / f"{Path(filename).stem}_defect_location_map.png", dpi=180, bbox_inches="tight"); plt.show()

# ---------------- 13. REPORT ----------------
print("\n" + "=" * 72 + "\nPIPELINEAI — INSPECTION, LOCATION AND SIZE REPORT (v20)\n" + "=" * 72)
if SCALE_IS_ESTIMATE:
    print("*" * 72)
    print(f"* WARNING: SCALE IS A PLACEHOLDER ESTIMATE ({k:.3f} mm per pixel).")
    print("* All mm values and all WITHIN/EXCEEDS verdicts below are therefore NOT RELIABLE.")
    print("* Set SCALE_MM_PER_PX, IMAGE_LENGTH_MM or CALIB to the real scale of the film.")
    print("*" * 72)
print("Image:", filename, f"({original_width}x{original_height})")
print(f"Region mode: {REGION_MODE} | ROI: {WELD_ROI_MODE}, {n_roi_parts} part(s), {roi_orig.mean() * 100:.1f}% of image")
print("Patches classified:", len(patch_results), "| skipped outside ROI:", skipped)
print("Flagged defect patches:", len(defect_patches),
      "| with gate candidates:", len(cam_records), "| flagged but no dark-anomaly candidate:", len(gate_vetoed))

print("\nREFERENCE AND SCALE")
print(f"  Measured along image '{MEASURE_AXIS}'. Datum (0) at pixel {datum:.0f}; distance grows toward "
      f"{'larger' if DIRECTION == 1 else 'smaller'} pixel values.")
print(f"  Scale: {k:.4f} mm/pixel (source: {scale_source}){EST_TAG}")
print(f"  Box-edge uncertainty about ±{LOC_TOLERANCE_PX * k:.1f} mm per edge; BORDERLINE band = ±{tol_mm:.1f} mm around each limit.")
print("  Acceptance limits used (largest dimension of one indication): "
      + ", ".join(f"{c} {v:g} mm" for c, v in ACCEPT_LIMITS_MM.items()))

print(f"\nDEFECTS (sorted from the datum, {len(records)} found)")
if not records:
    print("  No region produced. Check the top-patch table: if the model sees defects but the gate finds no dark "
          "anomaly, try GATE z_seed=3.0 / z_grow=1.5, or lower CONFIDENCE_THRESHOLD.")
for r in records:
    b = r["box"]
    cl = clock_text(r["centre"])
    weak = "  (weak: patches here are mostly 'No Defect')" if r["def_p"] < 0.5 else ""
    print(f"  D{r['id']} | {r['cls'] or 'unknown'} (class vote {r['cls_p'] * 100:.0f}%, P(any defect) {r['def_p'] * 100:.0f}%){weak}")
    print(f"      from datum: {fm(r['start'])} to {fm(r['end'])} | centre {fm(r['centre'])}")
    print(f"      size: {fm(r['length'])} along the weld x {fm(r['across_ext'])} across | largest dimension {r['size_mm']:.1f} mm")
    print(f"      position across weld: {side_text(r['offset'])}")
    if cl:
        print(f"      position: {cl}")
    print(f"      CHECK vs your limit: {r['verdict']} - {r['why']}")
    print(f"      pixel box: x={b['rx1']}–{b['rx2']}, y={b['ry1']}–{b['ry2']}")
    if r["gap_edge"] is not None:
        print(f"      to D{r['id'] + 1}: gap along weld {fm(r['gap_edge'])}"
              + (" (overlap along the weld)" if r["gap_edge"] == 0 else "")
              + f" | centre-to-centre {fm(abs(r['gap_centre']))} | straight line {fm(r['gap_line'])}")

if records:
    n_ex = sum(r["verdict"] == "EXCEEDS" for r in records)
    n_bl = sum(r["verdict"] == "BORDERLINE" for r in records)
    n_ok = sum(r["verdict"] == "WITHIN" for r in records)
    n_un = sum(r["verdict"] == "UNKNOWN" for r in records)
    print(f"\nSUMMARY vs your limits: {n_ex} exceed | {n_bl} borderline | {n_ok} within | {n_un} unknown class")
    cum = {}
    for r in records:
        if r["cls"]:
            cum[r["cls"]] = cum.get(r["cls"], 0.0) + r["size_mm"]
    if cum:
        print("Cumulative size per class (information only; this check is per indication): "
              + ", ".join(f"{c}: {v:.1f} mm" for c, v in cum.items()))
    if n_ex:
        print("-> At least one candidate indication is larger than the limit you gave. Confirm on the film before any decision.")
if 1 < len(records) <= 10:
    print(f"\nSTRAIGHT-LINE DISTANCE BETWEEN DEFECT CENTRES (mm)")
    print("        " + " ".join(f"D{r['id']:<6}" for r in records))
    for a in records:
        row = [f"{math.hypot(a['a_cen_px'] - c['a_cen_px'], a['across_cen'] - c['across_cen']) * k:<7.1f}" for c in records]
        print(f"  D{a['id']:<5} " + " ".join(row))

if SAVE_CSV and records:
    csv_path = OUTPUT_DIR / (Path(filename).stem + "_defect_report.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "class", "class_vote_pct", "p_any_defect_pct", "start_mm", "end_mm", "centre_mm",
                    "along_weld_mm", "across_weld_mm", "largest_dim_mm", "limit_mm", "check", "scale_mm_per_px",
                    "scale_is_estimate", "gap_to_next_edge_mm", "gap_to_next_centre_mm", "straight_line_to_next_mm",
                    "pixel_x1", "pixel_y1", "pixel_x2", "pixel_y2", "clock_position"])
        for r in records:
            b = r["box"]; g = lambda v: "" if v is None else round(v * k, 2)
            w.writerow([r["id"], r["cls"], round(r["cls_p"] * 100), round(r["def_p"] * 100),
                        round(r["start"] * k, 2), round(r["end"] * k, 2), round(r["centre"] * k, 2),
                        round(r["length"] * k, 2), round(r["across_ext"] * k, 2), round(r["size_mm"], 2),
                        ACCEPT_LIMITS_MM.get(r["cls"], ""), r["verdict"], round(k, 5), SCALE_IS_ESTIMATE,
                        g(r["gap_edge"]), g(r["gap_centre"]), g(r["gap_line"]),
                        b["rx1"], b["ry1"], b["rx2"], b["ry2"], clock_text(r["centre"])])
    print("\nCSV report saved:", csv_path)

print("\nOUTPUT FOLDER:", OUTPUT_DIR)
print("Saved visual outputs (if generated) in the output folder.")
print("\nIMPORTANT:")
if SCALE_IS_ESTIMATE:
    print("- THE SCALE IS A GUESS. Do not give these mm values or verdicts to the field team until you set the real scale.")
print("- Regions come from a classifier + Grad-CAM; they are candidate regions, not validated defect boundaries or sizes.")
print("- Sizes are the largest box dimension, which usually over-estimates a thin defect and ignores film magnification and pipe curvature.")
print("- Class comes from a vote of overlapping patches and can be wrong; porosity vs lack of penetration can use different limits.")
print("- The limits are the ones you entered, not a code check (API 1104 / ASME B31.8 not applied). Crack = 0 mm is an assumption.")
print("- Confirm every position and size on the original film before marking or repairing.")
print("- Final weld acceptance requires qualified engineer review.")