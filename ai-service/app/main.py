
import sys
import json
import logging
import shutil
from pathlib import Path
from datetime import datetime

import spaces
import torch

from gradio import Server
from gradio.data_classes import FileData

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import HTTPException

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AI_SERVICE_DIR = PROJECT_ROOT / "ai-service"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(AI_SERVICE_DIR))

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
INSPECTION_RESULTS_DIR = OUTPUTS_DIR / "inspection_results"
ORIGINAL_IMAGES_DIR = OUTPUTS_DIR / "original_images"

for directory in (
    OUTPUTS_DIR,
    INSPECTION_RESULTS_DIR,
    ORIGINAL_IMAGES_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================
# IMPORTS
# ============================================================

from app.routers.report_routes import router as report_router
from app.services import model_service
from app.services.inspection_service import run_inspection

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("PipelineAI")

# ============================================================
# LOAD SG-DINOv2 MODEL
# ============================================================

logger.info("Loading PipelineAI SG-DINOv2 model...")

model_service.load_model()

logger.info("Model loaded on device: %s", model_service.device)

# ============================================================
# GRADIO SERVER
# ============================================================

app = Server(
    title="PipelineAI",
    description="SG-DINOv2 weld image inspection API",
    version="1.0.0",
)

# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://pipelineai12.netlify.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# STATIC OUTPUT FILES
# ============================================================

app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_DIR),
    name="outputs",
)

# ============================================================
# EXISTING PDF REPORT API
# ============================================================

app.include_router(
    report_router,
    prefix="/api/v1",
)

# ============================================================
# GPU INSPECTION FUNCTION
# ============================================================

def run_gpu_inspection(image_path: str):

    logger.info("Starting GPU inspection...")

    result = run_inspection(
        image_path,
        output_dir=OUTPUTS_DIR,
    )

    logger.info("GPU inspection completed.")

    return result

# ============================================================
# GRADIO QUEUED API ENDPOINT
# ============================================================

@app.api(
    name="analyze",
    concurrency_limit=1,
)
@spaces.GPU(duration=120)
def analyze_image(image_file: FileData) -> str:

    logger.info("Received image analysis request.")

    # Get uploaded image path
    if isinstance(image_file, dict):
        uploaded_path = image_file.get("path")
    else:
        uploaded_path = image_file.path

    if not uploaded_path:
        raise HTTPException(
            status_code=400,
            detail="No image was uploaded.",
        )

    uploaded_path = Path(uploaded_path)

    if not uploaded_path.is_file():
        raise HTTPException(
            status_code=400,
            detail="Uploaded image could not be found.",
        )

    # Validate image format
    allowed_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    }

    suffix = uploaded_path.suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format.",
        )

    # Generate inspection ID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    inspection_id = f"INS-{timestamp}"

    original_image_path = (
        ORIGINAL_IMAGES_DIR / f"{inspection_id}{suffix}"
    )

    shutil.copy2(
        uploaded_path,
        original_image_path,
    )

    logger.info(
        "Image uploaded for inspection: %s",
        inspection_id,
    )

    try:

        # Run complete inspection
        result = run_gpu_inspection(
            str(original_image_path)
        )

        if not isinstance(result, dict):
            raise TypeError(
                "run_inspection() did not return a dictionary."
            )

        # Add inspection information
        result["inspection_id"] = inspection_id
        result["original_image_path"] = str(
            original_image_path
        )

        # Convert artifact paths into browser-accessible URLs
        artifacts = result.get("artifacts", {})

        for key, artifact_path in artifacts.items():

            artifact_path = Path(artifact_path).resolve()

            try:
                relative_path = artifact_path.relative_to(
                    OUTPUTS_DIR.resolve()
                )

                result["artifacts"][key] = (
                    "/outputs/" + relative_path.as_posix()
                )

            except ValueError:

                logger.warning(
                    "Artifact is outside OUTPUTS_DIR: %s",
                    artifact_path,
                )

        # Save inspection JSON for PDF report generation
        json_path = (
            INSPECTION_RESULTS_DIR
            / f"{inspection_id}.json"
        )

        with json_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
                default=str,
            )

        logger.info(
            "Inspection saved successfully: %s",
            inspection_id,
        )

        logger.info("Returning inspection results to frontend.")

        return json.dumps(
            result,
            ensure_ascii=False,
            default=str,
        )

    except Exception as exc:

        logger.exception("Inspection failed.")

        raise RuntimeError(
            f"{type(exc).__name__}: {str(exc)}"
        ) from exc

# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "message": "PipelineAI API is running",
        "application": "PipelineAI",
        "model": "SG-DINOv2",
        "inspection_api": "/gradio_api/call/analyze",
        "report_api": "/api/v1/reports/generate/{inspection_id}",
    }

# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "PipelineAI",
        "model": "SG-DINOv2",
        "device": str(model_service.device),
        "cuda_available": torch.cuda.is_available(),
    }

# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
    )
