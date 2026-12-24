"""REST API. Run with: uvicorn review_rag.api:app"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from review_rag.answer import LLM, Claim, LLMError, answer
from review_rag.search import HybridSearch, Review

Category = Literal["Sports and Outdoors", "Cell Phones and Accessories", "Home and Kitchen"]


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    category: Category | None = None
    k: int = Field(default=5, ge=1, le=20, description="How many reviews to retrieve")


class AskOut(BaseModel):
    claims: list[Claim] = Field(description="Statements whose quote was found in the cited review")
    rejected: list[Claim] = Field(description="Statements whose quote was not found. Do not trust these")
    sources: list[Review]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.search = HybridSearch.load()
    app.state.llm = LLM.from_env()
    yield


app = FastAPI(title="Review RAG Transformer", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search")
def search(body: Query, request: Request) -> list[Review]:
    try:
        return request.app.state.search.search(body.query, body.k, body.category)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/ask")
def ask(body: Query, request: Request) -> AskOut:
    sources = search(body, request)
    try:
        result = answer(body.query, sources, request.app.state.llm)
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    return AskOut(claims=result.claims, rejected=result.rejected, sources=sources)
