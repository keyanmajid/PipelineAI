
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    gaussian_filter,
    label,
)


PATCH_SIZE = 224
CAM_BLOCKS = (10, 11)


def _attention_from_output(output: Any):
    """Extract the attention tensor returned by a Hugging Face attention layer."""
    if (
        isinstance(output, (tuple, list))
        and len(output) >= 2
        and torch.is_tensor(output[1])
        and output[1].ndim >= 3
    ):
        return output[1]

    return None


def generate_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    device: torch.device | str | None = None,
) -> dict:
    if device is None:
        device = next(model.parameters()).device

    device = torch.device(device)
    model.eval()
    model.zero_grad(set_to_none=True)

    # Frozen weights + an input that does NOT require grad = blocks 0-9 build no graph.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.requires_grad_(False)

    x = input_tensor.to(device).float().detach().clone()

    layers = model.backbone.encoder.layer
    stored_attention = {10: None, 11: None}
    handles = []

    def make_hook(block_index: int):
        def hook(_module, _inputs, output):
            attention = _attention_from_output(output)
            if attention is not None and attention.requires_grad:
                attention.retain_grad()
                stored_attention[block_index] = attention
        return hook

    def start_graph_after_block_9(_module, _inputs, output):
        # Backward now only has to run through blocks 10-11, the final norm and the head.
        if isinstance(output, (tuple, list)):
            return (output[0].detach().requires_grad_(True),) + tuple(output[1:])
        return output.detach().requires_grad_(True)

    try:
        for block_index in CAM_BLOCKS:
            handles.append(layers[block_index].attention.register_forward_hook(make_hook(block_index)))
        handles.append(layers[9].register_forward_hook(start_graph_after_block_9))

        with torch.enable_grad():
            backbone_output = model.backbone(pixel_values=x)
            cls_token = backbone_output.last_hidden_state[:, 0, :]
            logits = model.head(cls_token)

            probabilities = torch.softmax(logits.detach().float(), dim=-1)[0].cpu().numpy()
            predicted_class = int(logits.detach().argmax(dim=-1).item())
            selected_class = predicted_class if target_class is None else int(target_class)

            if selected_class < 0 or selected_class >= logits.shape[-1]:
                raise ValueError(f"Invalid target class index: {selected_class}")

            logits[0, selected_class].backward()

        cams = {}

        for block_index in CAM_BLOCKS:
            attention = stored_attention[block_index]

            if attention is None:
                raise RuntimeError(
                    f"Attention tensor unavailable for block {block_index}. "
                    "Check the SG-DINOv2 attention implementation."
                )
            if attention.grad is None:
                raise RuntimeError(f"Attention gradients unavailable for block {block_index}.")

            cam = torch.relu(
                attention.detach()[0, :, 0, 1:] * attention.grad.detach()[0, :, 0, 1:]
            ).sum(dim=0)

            token_count = int(cam.numel())
            grid_size = int(round(token_count ** 0.5))

            if grid_size * grid_size != token_count:
                raise RuntimeError(f"Expected a square patch-token grid, got {token_count} tokens.")

            cams[f"cam{block_index}"] = cam.float().cpu().numpy().reshape(grid_size, grid_size)

        cam10 = cams["cam10"] / (float(cams["cam10"].max()) + 1e-8)
        cam11 = cams["cam11"] / (float(cams["cam11"].max()) + 1e-8)
        cams["cam10"], cams["cam11"], cams["multi"] = cam10, cam11, cam10 + cam11

        return {
            "cams": cams,
            "predicted_class": predicted_class,
            "target_class": selected_class,
            "probabilities": probabilities.tolist(),
        }

    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)


def upsample_cam(
    cam: np.ndarray,
    output_size: tuple[int, int] = (PATCH_SIZE, PATCH_SIZE),
    sigma: float = 0.7,
) -> np.ndarray:
    """Smooth a token CAM and resize it to the input patch dimensions."""
    cam = np.asarray(cam, dtype=np.float32)

    if cam.ndim != 2:
        raise ValueError("CAM must be a 2D array.")

    cam = gaussian_filter(cam, sigma=sigma)

    tensor = torch.from_numpy(cam)[None, None]

    resized = F.interpolate(
        tensor,
        size=output_size,
        mode="bicubic",
        align_corners=False,
    )[0, 0]

    resized = torch.clamp(resized, min=0).numpy()
    resized = resized / (float(resized.max()) + 1e-8)

    return resized.astype(np.float32)


def _disk(radius: int) -> np.ndarray:
    radius = max(0, int(radius))
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def detect_dark_anomalies(
    gray: np.ndarray,
    roi_mask: np.ndarray,
    z_seed: float = 4.0,
    z_grow: float = 2.0,
    min_area: int = 80,
    close_radius: int = 3,
    tolerance_px: int = 7,
    border: int = 4,
) -> dict:
    """
    Find dark local anomalies inside a patch ROI.

    This is an image-processing gate, not a validated defect detector.
    """
    gray = np.asarray(gray, dtype=np.float32)
    roi_mask = np.asarray(roi_mask, dtype=bool)

    if gray.shape != roi_mask.shape:
        raise ValueError("Gray image and ROI mask must have identical shapes.")

    if not roi_mask.any():
        empty = np.zeros_like(roi_mask, dtype=bool)
        return {"seed_mask": empty, "near_mask": empty, "z_score": np.zeros_like(gray)}

    difference = (
        gaussian_filter(gray, 20.0)
        - gaussian_filter(gray, 2.0)
    )

    values = (
        difference[roi_mask]
        if int(roi_mask.sum()) > 200
        else difference.ravel()
    )

    median = float(np.median(values))
    robust_sigma = (
        1.4826 * float(np.median(np.abs(values - median))) + 1e-6
    )

    z_score = (difference - median) / robust_sigma
    z_score[~roi_mask] = -10.0

    if border > 0:
        z_score[:border, :] = -10.0
        z_score[-border:, :] = -10.0
        z_score[:, :border] = -10.0
        z_score[:, -border:] = -10.0

    components, component_count = label(z_score > z_grow)
    seed_mask = np.zeros_like(roi_mask, dtype=bool)

    for component_id in range(1, component_count + 1):
        component = components == component_id

        if (
            int(component.sum()) >= int(min_area)
            and float(z_score[component].max()) >= float(z_seed)
        ):
            seed_mask |= component

    if seed_mask.any():
        seed_mask = binary_closing(
            seed_mask,
            structure=_disk(close_radius),
        ) & roi_mask

        near_mask = binary_dilation(
            seed_mask,
            structure=_disk(tolerance_px),
        ) & roi_mask
    else:
        near_mask = np.zeros_like(seed_mask)

    return {
        "seed_mask": seed_mask,
        "near_mask": near_mask,
        "z_score": z_score.astype(np.float32),
    }


def make_evidence_region(
    cam: np.ndarray,
    near_mask: np.ndarray,
    threshold: float = 0.40,
) -> dict:
    """Restrict a Grad-CAM heatmap to the dark-anomaly candidate neighborhood."""
    near_mask = np.asarray(near_mask, dtype=bool)

    raw_heat = upsample_cam(cam, output_size=near_mask.shape)
    raw_heat = raw_heat / (float(raw_heat.max()) + 1e-8)

    if not near_mask.any():
        return {
            "raw_heatmap": raw_heat,
            "heatmap": np.zeros_like(raw_heat),
            "region_mask": np.zeros_like(near_mask),
        }

    restricted_heat = raw_heat * gaussian_filter(
        near_mask.astype(np.float32),
        sigma=2.0,
    )

    restricted_heat = restricted_heat / (
        float(restricted_heat.max()) + 1e-8
    )

    region_mask = restricted_heat >= float(threshold)

    return {
        "raw_heatmap": raw_heat.astype(np.float32),
        "heatmap": restricted_heat.astype(np.float32),
        "region_mask": region_mask,
    }


def make_patch_gray(image: Image.Image) -> np.ndarray:
    """Convert a patch to a 224x224 grayscale float image in [0, 1]."""
    return (
        np.asarray(
            image.convert("L").resize(
                (PATCH_SIZE, PATCH_SIZE),
                Image.Resampling.BICUBIC,
            ),
            dtype=np.float32,
        )
        / 255.0
    )


def build_probability_map(
    patch_results: list[dict],
    image_shape: tuple[int, int],
    patch_size: int = PATCH_SIZE,
) -> np.ndarray:
    """
    Blend overlapping patch-level P(any defect) values into a full-image map.

    Each patch result must contain:
      box: (x1, y1, x2, y2)
      probabilities: list/array, with No Defect at index 0
    """
    height, width = image_shape

    window_1d = np.hanning(patch_size + 2)[1:-1].astype(np.float32)
    patch_weight = np.outer(window_1d, window_1d)

    accumulated = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    for result in patch_results:
        x1, y1, x2, y2 = result["box"]
        probabilities = np.asarray(
            result["probabilities"],
            dtype=np.float32,
        )

        if probabilities.size < 2:
            continue

        expected_shape = (y2 - y1, x2 - x1)

        if expected_shape != (patch_size, patch_size):
            raise ValueError(
                f"Patch box has shape {expected_shape}; "
                f"expected {(patch_size, patch_size)}."
            )

        probability_any_defect = float(1.0 - probabilities[0])

        accumulated[y1:y2, x1:x2] += (
            patch_weight * probability_any_defect
        )
        weight_sum[y1:y2, x1:x2] += patch_weight

    probability_map = np.divide(
        accumulated,
        weight_sum,
        out=np.zeros_like(accumulated),
        where=weight_sum > 1e-6,
    )

    return np.clip(probability_map, 0.0, 1.0)
