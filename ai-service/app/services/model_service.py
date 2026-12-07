import sys
from pathlib import Path
from collections import Counter

import torch
import torch.nn.functional as F
from PIL import Image

# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_LOADER_PATH = PROJECT_ROOT / "model_loader.py"

CLASS_NAMES = [
    "No Defect",
    "Lack of Penetration",
    "Porosity",
    "Crack"
]

PATCH_SIZE = 224
STRIDE = 112
BATCH_SIZE = 4

CONFIDENCE_THRESHOLD = 0.40

model = None
eval_tf = None
device = torch.device("cpu")
USE_AMP = False
USE_TTA = False


# ============================================================
# LOAD YOUR EXACT SG-DINOv2 MODEL
# ============================================================

def load_model():
    global model, eval_tf, CLASS_NAMES
    global device, USE_AMP, USE_TTA

    if model is not None:
        return

    if not MODEL_LOADER_PATH.exists():
        raise FileNotFoundError(
            f"Model loader not found: {MODEL_LOADER_PATH}"
        )

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    loader_globals = {
        "__file__": str(MODEL_LOADER_PATH),
        "__name__": "pipelineai_model_loader"
    }

    loader_code = MODEL_LOADER_PATH.read_text(
        encoding="utf-8"
    )

    exec(
        compile(
            loader_code,
            str(MODEL_LOADER_PATH),
            "exec"
        ),
        loader_globals
    )

    model = loader_globals["model"]
    eval_tf = loader_globals["eval_tf"]
    CLASS_NAMES = loader_globals["CLASS_NAMES"]
    device = loader_globals["device"]
    USE_AMP = loader_globals["USE_AMP"]
    USE_TTA = loader_globals["USE_TTA"]

    model.eval()

    print("PipelineAI SG-DINOv2 model loaded successfully.")


# ============================================================
# GENERATE OVERLAPPING 224x224 PATCHES
# ============================================================

def get_patch_positions(image_width, image_height):

    if image_width < PATCH_SIZE or image_height < PATCH_SIZE:
        raise ValueError(
            f"Image must be at least {PATCH_SIZE}x{PATCH_SIZE}. "
            f"Received {image_width}x{image_height}."
        )

    def get_starts(length):
        positions = list(
            range(0, length - PATCH_SIZE + 1, STRIDE)
        )

        final_position = length - PATCH_SIZE

        if positions[-1] != final_position:
            positions.append(final_position)

        return positions

    x_positions = get_starts(image_width)
    y_positions = get_starts(image_height)

    patches = []

    for y in y_positions:
        for x in x_positions:
            patches.append({
                "x1": x,
                "y1": y,
                "x2": x + PATCH_SIZE,
                "y2": y + PATCH_SIZE
            })

    return patches


# ============================================================
# CLASSIFY PATCHES IN BATCHES
# ============================================================

def classify_patches(image, patch_positions):

    results = []

    for start in range(0, len(patch_positions), BATCH_SIZE):

        batch_positions = patch_positions[
            start:start + BATCH_SIZE
        ]

        tensors = []

        for position in batch_positions:

            patch = image.crop((
                position["x1"],
                position["y1"],
                position["x2"],
                position["y2"]
            ))

            tensor = eval_tf(patch)
            tensors.append(tensor)

        batch_tensor = torch.stack(tensors).to(device)

        with torch.inference_mode():

            logits = model(batch_tensor)

            probabilities = F.softmax(
                logits,
                dim=1
            )

            predicted_indices = torch.argmax(
                probabilities,
                dim=1
            )

        for i, position in enumerate(batch_positions):

            predicted_index = int(
                predicted_indices[i].item()
            )

            confidence = float(
                probabilities[i, predicted_index].item()
            )

            patch_probabilities = {
                class_name: round(
                    float(probabilities[i, class_index].item()),
                    4
                )
                for class_index, class_name
                in enumerate(CLASS_NAMES)
            }

            results.append({
                **position,
                "class": CLASS_NAMES[predicted_index],
                "class_index": predicted_index,
                "confidence": round(confidence, 4),
                "probabilities": patch_probabilities
            })

    return results


# ============================================================
# ANALYZE COMPLETE IMAGE USING PATCH-BASED INFERENCE
# ============================================================

def analyze_image(image_path: str):

    if model is None:
        load_model()

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    image = Image.open(path).convert("RGB")

    image_width, image_height = image.size

    print("\nStarting PipelineAI patch-based analysis...")
    print(f"Image dimensions: {image_width} x {image_height}")

    patch_positions = get_patch_positions(
        image_width,
        image_height
    )

    print(f"Total patches: {len(patch_positions)}")

    patch_results = classify_patches(
        image,
        patch_positions
    )

    # --------------------------------------------------------
    # COUNT PREDICTIONS ACROSS ALL PATCHES
    # --------------------------------------------------------

    class_counts = Counter(
        result["class"]
        for result in patch_results
    )

    # The most frequently predicted class is the dominant
    # patch-level prediction for the complete image.
    dominant_class = class_counts.most_common(1)[0][0]

    dominant_patches = [
        result for result in patch_results
        if result["class"] == dominant_class
    ]

    dominant_confidence = sum(
        result["confidence"]
        for result in dominant_patches
    ) / len(dominant_patches)

    # --------------------------------------------------------
    # AVERAGE CLASS PROBABILITIES
    # --------------------------------------------------------

    mean_probabilities = {}

    for class_name in CLASS_NAMES:

        mean_value = sum(
            result["probabilities"][class_name]
            for result in patch_results
        ) / len(patch_results)

        mean_probabilities[class_name] = round(
            mean_value,
            4
        )

    # --------------------------------------------------------
    # STRICT DEFECT CONFIDENCE FILTER
    # Only predictions ABOVE 40% are reported as candidates.
    # No Defect is never included in this list.
    # --------------------------------------------------------

    detected_defects = [
        result for result in patch_results
        if result["class_index"] != 0
        and result["confidence"] > CONFIDENCE_THRESHOLD
    ]

    detected_classes = sorted(set(
        result["class"]
        for result in detected_defects
    ))

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    result = {
        "image": path.name,

        "image_dimensions": {
            "width": image_width,
            "height": image_height
        },

        "model": "SG-DINOv2",
        "architecture": "DINOv2 Base + LRPB + RSDG",

        "inference_method": "Overlapping 224x224 patches",

        "patch_settings": {
            "patch_size": PATCH_SIZE,
            "stride": STRIDE,
            "total_patches": len(patch_results),
            "batch_size": BATCH_SIZE
        },

        "prediction": dominant_class,

        "confidence": round(
            dominant_confidence,
            4
        ),

        "patch_vote_ratio": round(
            len(dominant_patches) / len(patch_results),
            4
        ),

        "mean_probabilities": mean_probabilities,

        "patch_class_counts": {
            name: class_counts.get(name, 0)
            for name in CLASS_NAMES
        },

        "confidence_threshold": CONFIDENCE_THRESHOLD,

        "detected_classes_above_threshold": detected_classes,

        "flagged_patch_count": len(detected_defects),

        "detected_defects": detected_defects,

        "all_patch_results": patch_results,

        "device": str(device)
    }

    print("\n========== PIPELINEAI RESULTS ==========")
    print("Dominant prediction:", dominant_class)
    print(
        "Dominant-class confidence:",
        f"{dominant_confidence:.2%}"
    )

    print("\nPatch class counts:")

    for name in CLASS_NAMES:
        print(f"{name}: {class_counts.get(name, 0)}")

    print(
        "\nDefect patches above 40%:",
        len(detected_defects)
    )

    print(
        "Detected defect classes:",
        detected_classes
    )

    print("========================================\n")

    return result