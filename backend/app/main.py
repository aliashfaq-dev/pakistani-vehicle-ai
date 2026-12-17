from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .pipeline import analyze_video

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", ROOT / "uploads"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Pakistani Vehicle AI", version="0.1.0")
origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if value.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "pakistani-vehicle-ai-api"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), conf: float = Form(0.35), sample_every: int = Form(3)) -> dict[str, Any]:
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(415, "Use MP4, MOV, AVI, MKV or WEBM video")
    if not 0.05 <= conf <= 0.95 or not 1 <= sample_every <= 30:
        raise HTTPException(422, "Invalid confidence or frame sampling value")
    job_id = uuid.uuid4().hex
    source = UPLOAD_DIR / f"{job_id}{suffix}"
    try:
        size = 0
        with source.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"Video exceeds {MAX_UPLOAD_MB} MB")
                target.write(chunk)
        if size == 0:
            raise HTTPException(400, "Uploaded video is empty")
        return analyze_video(source, OUTPUT_DIR, job_id, conf=conf, sample_every=sample_every)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {type(exc).__name__}: {exc}") from exc
    finally:
        source.unlink(missing_ok=True)
        await file.close()
