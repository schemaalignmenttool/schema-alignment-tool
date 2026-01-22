from __future__ import annotations

import os

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware

try:  # pragma: no cover
    from .pipeline import run_pipeline
except ImportError:  # pragma: no cover
    from pipeline import run_pipeline

try:  # pragma: no cover
    from .evaluation import build_aggregated_evaluation_charts
except ImportError:  # pragma: no cover
    from evaluation import build_aggregated_evaluation_charts  # type: ignore

app = FastAPI(title="Schema Alignment Tool API")


def _resolve_allowed_origins() -> tuple[list[str], str | None]:
    raw_origins = os.getenv("SCHEMA_ALIGNMENT_ALLOWED_ORIGINS")
    if raw_origins:
        origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
        return origins or ["http://localhost:5173"], None
    default_origins = sorted(
        {
            "http://localhost",
            "http://localhost:5173",
            "http://127.0.0.1",
            "http://127.0.0.1:5173",
        }
    )
    return default_origins, r"http://(localhost|127\.0\.0\.1)(:\d+)?$"


allowed_origins, allow_origin_regex = _resolve_allowed_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=allow_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/example")
def read_example():
    return {"message": "Hello from FastAPI"}


@app.post("/align")
async def align(
    source_dataset: UploadFile = File(...),
    target_dataset: UploadFile = File(...),
    source_description: UploadFile | None = File(None),
    source_semantic: UploadFile | None = File(None),
    target_description: UploadFile | None = File(None),
    target_semantic: UploadFile | None = File(None),
    ground_truth: UploadFile | None = File(None),
    approach: str = Form("single_user_agent"),
    integration_mode: str = Form("convert_only"),
    evaluate: bool = Form(False),
):
    source_content = await source_dataset.read()
    target_content = await target_dataset.read()
    src_desc_text = None
    if source_description:
        src_desc_bytes = await source_description.read()
        src_desc_text = src_desc_bytes.decode("utf-8", errors="ignore") if src_desc_bytes else None
    tgt_desc_text = None
    if target_description:
        tgt_desc_bytes = await target_description.read()
        tgt_desc_text = tgt_desc_bytes.decode("utf-8", errors="ignore") if tgt_desc_bytes else None
    src_sem_bytes = await source_semantic.read() if source_semantic else None
    tgt_sem_bytes = await target_semantic.read() if target_semantic else None
    gt_bytes = await ground_truth.read() if ground_truth else None
    try:
        result = run_pipeline(
            source_bytes=source_content,
            source_name=source_dataset.filename,
            target_bytes=target_content,
            target_name=target_dataset.filename,
            src_ttl=src_sem_bytes,
            src_txt=src_desc_text,
            tgt_ttl=tgt_sem_bytes,
            tgt_txt=tgt_desc_text,
            approach=approach,
            integration_mode=integration_mode,
            ground_truth=gt_bytes,
            ground_truth_name=ground_truth.filename if ground_truth else None,
            evaluate=evaluate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result


@app.post("/aggregated-evaluation/charts")
def aggregated_evaluation_charts(payload: dict = Body(...)):
    try:
        return build_aggregated_evaluation_charts(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
