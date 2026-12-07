
# ================================================================
# PIPELINEAI - LOAD FINAL SG-DINOv2 MODEL
# Base + LRPB (block 10) + RSDG (block 11) + Stage A + Stage B
#
# Local PC / VS Code version - no Google Colab required.
#
# Defines:
# model, eval_tf, CLASS_NAMES, device, USE_AMP, USE_TTA
# ================================================================

import math
import json
import inspect
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from transformers import AutoModel


# ================================================================
# 1. LOCAL PATHS
# ================================================================

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"

BASE_CKPT = CHECKPOINT_DIR / "stageB_finetune_best.pt"

RUN_DIR = CHECKPOINT_DIR / "LRPB_RSDG_combined"

STAGE_A_CKPT = RUN_DIR / "checkpoints" / "stageA_best.pt"
STAGE_B_CKPT = RUN_DIR / "checkpoints" / "stageB_best.pt"
RESULTS_JSON = CHECKPOINT_DIR / "results" / "final_results.json"


# Verify required files
required_files = [
    BASE_CKPT,
    STAGE_A_CKPT,
    STAGE_B_CKPT,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}\n\n"
            "Check your PipelineAI/checkpoints folder structure."
        )

print("All required model checkpoints found.")


# ================================================================
# 2. DEVICE AND CONSTANTS
# ================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_AMP = device.type == "cuda"

IMG_SIZE = 224

CLASS_NAMES = [
    "No Defect",
    "Lack of Penetration",
    "Porosity",
    "Crack"
]

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

LRPB_BLOCK = 10
RSDG_BLOCK = 11

RSDG_BOTTLENECK = 256
RSDG_ALPHA0 = 0.1

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0).total_memory / (1024**3),
            2
        ),
        "GB"
    )
else:
    print("Running on CPU.")


# ================================================================
# 3. LRPB
# ================================================================

class LRPBBias(nn.Module):

    def __init__(self, num_heads=12, grid=16):
        super().__init__()

        self.num_heads = num_heads
        self.grid = grid
        self.n = grid * grid

        r = 2 * grid - 1

        self.relative_bias = nn.Parameter(
            torch.zeros(num_heads, r, r)
        )

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(grid),
                torch.arange(grid),
                indexing="ij"
            )
        ).flatten(1)

        rel = (
            coords[:, :, None] - coords[:, None, :]
        ).permute(1, 2, 0).contiguous()

        rel[:, :, 0] += grid - 1
        rel[:, :, 1] += grid - 1
        rel[:, :, 0] *= r

        self.register_buffer(
            "idx",
            rel.sum(-1).long(),
            persistent=False
        )

    def forward(self, seq_len):

        if seq_len != self.n + 1:
            raise ValueError(
                f"Expected {self.n + 1} tokens, got {seq_len}"
            )

        flat = self.relative_bias.flatten(1)

        b = flat[:, self.idx.flatten()].reshape(
            self.num_heads,
            self.n,
            self.n
        )

        return F.pad(
            b,
            (1, 0, 1, 0),
            value=0.0
        ).unsqueeze(0)


class LRPBAttention(nn.Module):

    def __init__(self, original, grid=16):
        super().__init__()

        self.original = original

        self.h = (
            getattr(original, "num_heads", None)
            or getattr(original, "num_attention_heads", 12)
        )

        self.d = getattr(original, "head_dim", None) or 64

        self.lrpb = LRPBBias(self.h, grid)

    def _split(self, x):

        b, n, _ = x.shape

        return x.reshape(
            b, n, self.h, self.d
        ).permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states,
        head_mask=None,
        output_attentions=False,
        **kwargs
    ):

        o = self.original

        q, k, v = (
            self._split(o.q_proj(hidden_states)),
            self._split(o.k_proj(hidden_states)),
            self._split(o.v_proj(hidden_states))
        )

        scores = torch.matmul(
            q,
            k.transpose(-1, -2)
        ) / math.sqrt(self.d)

        scores = scores + self.lrpb(
            hidden_states.shape[1]
        ).to(
            device=scores.device,
            dtype=scores.dtype
        )

        attention = F.softmax(scores, dim=-1)

        p = getattr(o, "dropout", 0.0)

        p = (
            p.p if isinstance(p, nn.Dropout)
            else (p if isinstance(p, float) else 0.0)
        )

        attention = F.dropout(
            attention,
            p=p,
            training=self.training
        )

        if head_mask is not None:
            attention = attention * head_mask

        context = torch.matmul(
            attention, v
        ).permute(0, 2, 1, 3).contiguous()

        context = context.reshape(
            context.size(0),
            context.size(1),
            self.h * self.d
        )

        return o.o_proj(context), attention


# ================================================================
# 4. RSDG
# ================================================================

class RSDG(nn.Module):

    def __init__(
        self,
        dim=768,
        r=256,
        alpha0=0.1,
        zero_init_fc2=True
    ):
        super().__init__()

        self.fc1 = nn.Linear(dim, r)
        self.fc2 = nn.Linear(r, dim)
        self.act = nn.GELU()

        self.gate_scale = nn.Parameter(
            torch.tensor(alpha0, dtype=torch.float32)
        )

        if zero_init_fc2:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        self.last_gate = None
        self._x = None

    def gate(self, x):
        return torch.sigmoid(
            self.fc2(self.act(self.fc1(x)))
        )

    def forward(self, x, branch):

        g = self.gate(x)
        self.last_gate = g.detach()

        return branch * (
            1.0 + self.gate_scale * (2.0 * g - 1.0)
        )


def verify_layer(layer):

    assert type(layer).__name__ == "Dinov2Layer"

    required = [
        "norm1",
        "attention",
        "layer_scale1",
        "drop_path",
        "norm2",
        "mlp",
        "layer_scale2"
    ]

    for name in required:
        assert hasattr(layer, name), f"Missing {name}"

    source = inspect.getsource(type(layer).forward)

    tokens = [
        "self.norm1(",
        "self.attention(",
        "self.layer_scale1(",
        "self.norm2(",
        "self.mlp(",
        "self.layer_scale2("
    ]

    positions = [source.index(token) for token in tokens]

    assert positions == sorted(positions), (
        "Unexpected operation order in Dinov2Layer.forward"
    )


def install_rsdg(layer):

    verify_layer(layer)

    m = RSDG(
        768,
        RSDG_BOTTLENECK,
        RSDG_ALPHA0,
        True
    ).to(next(layer.parameters()).device)

    layer.rsdg = m

    def capture_input(mod, inp, out):
        m._x = inp[0]

    def gate_hook(mod, inp, out):
        result = m(m._x, out)
        m._x = None
        return result

    layer.norm2.register_forward_hook(capture_input)
    layer.layer_scale2.register_forward_hook(gate_hook)

    return m


# ================================================================
# 5. CLASSIFIER AND CHECKPOINT HELPERS
# ================================================================

class Classifier(nn.Module):

    def __init__(
        self,
        name="facebook/dinov2-base",
        n=4
    ):
        super().__init__()

        self.backbone = AutoModel.from_pretrained(
            name,
            attn_implementation="eager"
        )

        h = self.backbone.config.hidden_size

        self.head = nn.Sequential(
            nn.LayerNorm(h),
            nn.Dropout(0.1),
            nn.Linear(h, n)
        )

    def forward(self, pixel_values):

        output = self.backbone(
            pixel_values=pixel_values
        )

        return self.head(
            output.last_hidden_state[:, 0, :]
        )


def extract_state(checkpoint):

    if isinstance(checkpoint, dict):

        for key in (
            "state_dict",
            "model_state_dict",
            "model"
        ):

            if key in checkpoint:
                return checkpoint[key]

    return checkpoint


def remap_key(key):

    if key.startswith("module."):
        key = key[7:]

    replacements = [
        (
            ".attention.attention.query.",
            ".attention.q_proj."
        ),
        (
            ".attention.attention.key.",
            ".attention.k_proj."
        ),
        (
            ".attention.attention.value.",
            ".attention.v_proj."
        ),
        (
            ".attention.output.dense.",
            ".attention.o_proj."
        )
    ]

    for old, new in replacements:
        key = key.replace(old, new)

    return key


# ================================================================
# 6. BUILD MODEL AND LOAD BASE CHECKPOINT
# ================================================================

print("\nLoading DINOv2 Base...")

model = Classifier().to(device)

base_checkpoint = torch.load(
    BASE_CKPT,
    map_location="cpu",
    weights_only=False
)

base_sd = {
    remap_key(k): v
    for k, v in extract_state(base_checkpoint).items()
}

result = model.load_state_dict(
    base_sd,
    strict=False
)

assert not result.missing_keys and not result.unexpected_keys, (
    result.missing_keys[:5],
    result.unexpected_keys[:5]
)

print("Base checkpoint loaded successfully.")


# ================================================================
# 7. INSTALL LRPB AND RSDG
# ================================================================

print("\nInstalling LRPB and RSDG...")

backbone = model.backbone

blk = backbone.encoder.layer[LRPB_BLOCK]

assert hasattr(blk.attention, "q_proj"), (
    list(blk.attention._modules.keys())
)

blk.attention = LRPBAttention(
    blk.attention
).to(device)

install_rsdg(
    backbone.encoder.layer[RSDG_BLOCK]
)

model = model.to(device)

print("LRPB installed at block 10.")
print("RSDG installed at block 11.")


# ================================================================
# 8. LOAD STAGE A AND STAGE B
# ================================================================

for tag, path in (
    ("Stage A", STAGE_A_CKPT),
    ("Stage B", STAGE_B_CKPT)
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert "state" in checkpoint, (
        f"{path.name}: no 'state' key. "
        f"Found: {list(checkpoint.keys())}"
    )

    result = model.load_state_dict(
        checkpoint["state"],
        strict=False
    )

    assert not result.unexpected_keys, (
        f"{tag}: unexpected keys: "
        f"{result.unexpected_keys[:5]}"
    )

    print(
        f"{tag} loaded: "
        f"{len(checkpoint['state'])} tensors applied."
    )


# ================================================================
# 9. VERIFY MODEL MODULES
# ================================================================

model.eval()

n_lrpb = sum(
    p.numel()
    for name, p in model.named_parameters()
    if ".lrpb." in name
)

n_rsdg = sum(
    p.numel()
    for name, p in model.named_parameters()
    if ".rsdg." in name
)

assert n_lrpb == 11532, f"Unexpected LRPB params: {n_lrpb}"

assert n_rsdg == 394241, f"Unexpected RSDG params: {n_rsdg}"

alpha = (
    model.backbone.encoder.layer[RSDG_BLOCK]
    .rsdg.gate_scale.item()
)

print("\nModel verification successful.")

print(f"LRPB parameters: {n_lrpb:,}")
print(f"RSDG parameters: {n_rsdg:,}")
print(f"RSDG alpha: {alpha:.4f}")


# ================================================================
# 10. LOAD TTA CONFIGURATION
# ================================================================

if RESULTS_JSON.exists():

    with open(RESULTS_JSON, "r") as f:
        training_results = json.load(f)

    USE_TTA = bool(
        training_results.get("use_tta", False)
    )

    print("\nTTA configuration loaded from final_results.json.")

    print(
        "USE_TTA:",
        USE_TTA
    )

    print(
        "Recorded test accuracy:",
        training_results.get("test", {}).get("acc")
    )

    print(
        "Recorded macro F1:",
        training_results.get("test", {}).get("macro_f1")
    )

else:

    USE_TTA = False

    print(
        "\nWARNING: final_results.json not found. "
        "USE_TTA set to False."
    )


# ================================================================
# 11. FINAL STATUS
# ================================================================

model.eval()

print("\n" + "=" * 55)
print("PIPELINEAI SG-DINOv2 MODEL READY")
print("=" * 55)

print("Architecture: DINOv2 Base + LRPB + RSDG")
print("LRPB block:", LRPB_BLOCK)
print("RSDG block:", RSDG_BLOCK)
print("Classes:", CLASS_NAMES)
print("Device:", device)
print("AMP available:", USE_AMP)
print("TTA:", USE_TTA)

print("\nAvailable variables:")
print("model, eval_tf, CLASS_NAMES, device, USE_AMP, USE_TTA")

print("\nYou can now run your inspection notebook.")
