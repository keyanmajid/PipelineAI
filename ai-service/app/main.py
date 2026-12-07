import spaces

from pathlib import Path
from gradio import Server
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routers.report_routes import router as report_router
from app.routers.model_routes import router as model_router
from app.services import model_service

model_service.load_model()

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# GRADIO SERVER + FASTAPI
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
        "https://piplineai123.netlify.app",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STATIC INSPECTION ARTIFACTS
# ============================================================

app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_DIR),
    name="outputs",
)


# ============================================================
# EXISTING API ROUTES
# ============================================================

app.include_router(
    model_router,
    prefix="/api/v1",
)

app.include_router(
    report_router,
    prefix="/api/v1",
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "message": "PipelineAI API is running",
        "model_endpoint": "/api/v1/model/analyze",
        "report_endpoint": "/api/v1/reports/generate/{inspection_id}",
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "application": "PipelineAI",
    }
demo = app
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
    )