"""REST API. Run with: uvicorn review_rag.api:app"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from review_rag.pipeline import Pipeline


class ReviewIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    k: int = Field(default=3, ge=1, le=10, description="How many similar reviews to return")


class SourceOut(BaseModel):
    id: int
    text: str
    sentiment: str
    category: str
    score: float


class AnalysisOut(BaseModel):
    sentiment: str
    confidence: float
    length: str
    explanation: str
    sources: list[SourceOut]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = Pipeline()
    yield


app = FastAPI(title="Review RAG Transformer", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisOut)
def analyze(body: ReviewIn, request: Request):
    try:
        return AnalysisOut.model_validate(request.app.state.pipeline.analyze(body.text, body.k), from_attributes=True)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
