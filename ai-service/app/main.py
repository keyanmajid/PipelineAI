
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers.report_routes import router as report_router
from app.routers.model_routes import router as model_router


app = FastAPI(
    title="PipelineAI",
    description="SG-DINOv2 weld image inspection API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(model_router, prefix="/api/v1")
app.include_router(report_router, prefix="/api/v1")

@app.get("/")
def root():
    return {
        "message": "PipelineAI API is running",
        "model_endpoint": "/api/v1/model/analyze",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
