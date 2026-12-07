
import json
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from report_generator.report_service import generate_classification_report

router = APIRouter(prefix="/reports", tags=["Reports"])
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INSPECTION_RESULTS_DIR = PROJECT_ROOT / "outputs" / "inspection_results"
ORIGINAL_IMAGES_DIR = PROJECT_ROOT / "outputs" / "original_images"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class ReportMetadata(BaseModel):
    project_name: str
    pipeline_id: str
    weld_joint_id: str
    inspection_date: str | None = None
    inspection_method: str | None = None
    inspection_location: str | None = None
    inspector_name: str | None = None
    inspector_id: str | None = None


@router.post("/generate/{inspection_id}")
async def generate_report(
    inspection_id: str,
    metadata: ReportMetadata,
):
    # Validate inspection ID to prevent path traversal.
    if not inspection_id.startswith("INS-") or Path(inspection_id).name != inspection_id:
        raise HTTPException(status_code=400, detail="Invalid inspection ID.")

    inspection_path = INSPECTION_RESULTS_DIR / f"{inspection_id}.json"

    if not inspection_path.is_file():
        raise HTTPException(status_code=404, detail="Inspection result not found.")

    try:
        with inspection_path.open("r", encoding="utf-8") as file:
            inspection_result = json.load(file)

        original_image_path = inspection_result.get("original_image_path")

        if original_image_path:
            original_image_path = Path(original_image_path).resolve()

            # Only allow original images stored in PipelineAI's image directory.
            if not original_image_path.is_relative_to(ORIGINAL_IMAGES_DIR.resolve()):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid original image path.",
                )

            if not original_image_path.is_file():
                original_image_path = None

        result = await run_in_threadpool(
            generate_classification_report,
            inspection_result,
            metadata.model_dump(),
            original_image_path,
            REPORTS_DIR,
        )

        logger.info("Report generated: %s", result["report_id"])

        return {
            "message": "Report generated successfully.",
            **result,
            "download_url": f"/api/v1/reports/{result['report_id']}/download",
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Report generation failed.")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)}",
        ) from exc


@router.get("/{report_id}/download")
async def download_report(report_id: str):
    if not report_id.startswith("PAI-") or Path(report_id).name != report_id:
        raise HTTPException(status_code=400, detail="Invalid report ID.")

    pdf_path = REPORTS_DIR / f"{report_id}.pdf"

    if not pdf_path.is_file():
        raise HTTPException(status_code=404, detail="PDF report not found.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"{report_id}.pdf",
    )
