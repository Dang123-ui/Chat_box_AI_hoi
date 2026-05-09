from pathlib import Path
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.pipelines import MedicalQAPipelines


ROOT = Path(__file__).resolve().parent

app = FastAPI(title="AI hỏi API")
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")

pipelines = MedicalQAPipelines.from_config_file(
    os.getenv("MEDICAL_QA_CONFIG", "configs/pipelines.json")
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    pipeline: Literal["A", "B", "C", "D"] = "D"


class ChatResponse(BaseModel):
    answer: str
    citations: list[dict]
    latency_ms: int
    pipeline: str
    model_name: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    token_cost: float | None = None
    metrics: dict | None = None


@app.get("/")
def index():
    return FileResponse(ROOT / "code.html")


@app.get("/code.html")
def code_html():
    return FileResponse(ROOT / "code.html")


@app.get("/health")
def health():
    return {"status": "ok", "app": "AI hỏi"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Câu hỏi không được để trống.")

    result = pipelines.answer(question, pipeline=request.pipeline)
    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        latency_ms=result["latency_ms"],
        pipeline=result["config"],
        model_name=result.get("model_name"),
        prompt_version=result.get("prompt_version"),
        input_tokens=result.get("input_tokens"),
        output_tokens=result.get("output_tokens"),
        token_cost=result.get("token_cost"),
        metrics=result.get("metrics"),
    )


@app.get("/api/source/{chunk_id}")
def source_detail(chunk_id: str):
    index = pipelines._get_index()
    normalized = pipelines._display_chunk_id(chunk_id)
    variants = {chunk_id, normalized}
    if normalized.startswith("QA"):
        number_part = normalized[2:].split("_chunk", 1)[0]
        suffix = ""
        if "_chunk" in normalized:
            suffix = "_chunk" + normalized.split("_chunk", 1)[1]
        variants.add(f"QA0{number_part}{suffix}")

    for item in index.search_by_chunk_ids(list(variants)):
        doc = item.doc
        if pipelines._display_chunk_id(doc.chunk_id) == normalized:
            return {
                "chunk_id": pipelines._display_chunk_id(doc.chunk_id),
                "stored_chunk_id": doc.chunk_id,
                "title": doc.title,
                "question": doc.question,
                "answer": doc.answer,
                "content": doc.content,
                "source": doc.source,
                "score": item.score,
            }

    raise HTTPException(status_code=404, detail="Khong tim thay source.")
