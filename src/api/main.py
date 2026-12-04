
from fastapi import FastAPI
from src.api.routes.health import router as health_router
from src.api.routes.predict import router as predict_router
app = FastAPI(
    title="ThreatTrace API",
    description="Backend API for the ThreatTrace intrusion detection system",
    version="0.1.0",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
    },
)

app.include_router(health_router)
app.include_router(predict_router)

@app.get("/")
def root():
    return {
        "message": "ThreatTrace API is running",
        "status": "ok"
    }
