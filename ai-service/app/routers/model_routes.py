
import logging
import tempfile
from pathlib import Path
import json
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

from app.services.inspection_service import run_inspection

router = APIRouter(prefix="/model", tags=["Model"])

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INSPECTION_RESULTS_DIR = PROJECT_ROOT / "outputs" / "inspection_results"
ORIGINAL_IMAGES_DIR = PROJECT_ROOT / "outputs" / "original_images"

INSPECTION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

@router.post("/analyze")
async def analyze_uploaded_image(
    file: UploadFile = File(...)
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image.",
        )

    suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
    temp_path = None

    try:
        # Save uploaded image temporarily.
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty.",
            )

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp:
            temp.write(image_bytes)
            temp_path = Path(temp.name)
        # Preserve original image for PDF report generation.
            original_image_path = ORIGINAL_IMAGES_DIR / temp_path.name

            original_image_path.write_bytes(image_bytes)

            logger.info("Original image saved: %s", original_image_path)    

        logger.info("Image uploaded: %s (%d bytes)", suffix, len(image_bytes))
        logger.info("Starting SG-DINOv2 inspection pipeline...")

        # Run complete inspection pipeline without blocking async event loop.
        result = await run_in_threadpool(
            run_inspection,
            temp_path
        )
        result["original_image_path"] = str(original_image_path)
        logger.info("Inspection completed successfully.")

# Save complete inspection result as JSON.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_id = f"INS-{timestamp}"
        result["inspection_id"] = result_id

        json_path = INSPECTION_RESULTS_DIR / f"{result_id}.json"

        with json_path.open("w", encoding="utf-8") as json_file:
            json.dump(result, json_file, indent=4, ensure_ascii=False)

        logger.info("Inspection result saved: %s", json_path)

        return result

    except HTTPException:
        raise

    except Exception as exc:
        # Print the complete original exception and traceback.
        logger.exception("PipelineAI inspection failed.")

        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}",
        ) from exc

    finally:
        # Remove temporary uploaded image.
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
