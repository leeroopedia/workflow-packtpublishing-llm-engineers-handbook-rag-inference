"""
FastAPI application serving the RAG inference pipeline.

Exposes a POST /rag endpoint that accepts a user query and returns
an LLM-generated answer augmented with retrieved context from Qdrant.
"""

import opik
from fastapi import FastAPI, HTTPException
from opik import opik_context
from pydantic import BaseModel

from src.domain.embedded_chunks import EmbeddedChunk
from src.inference import InferenceExecutor, LLMInferenceSagemakerEndpoint
from src.rag.retriever import ContextRetriever
from src.settings import settings

from .observability import configure_opik

configure_opik()

app = FastAPI(
    title="RAG Inference API",
    description="RAG-augmented LLM inference endpoint backed by Qdrant and SageMaker.",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    """Request body for the /rag endpoint."""
    query: str


class QueryResponse(BaseModel):
    """Response body from the /rag endpoint."""
    answer: str


@opik.track
def call_llm_service(query: str, context: str | None) -> str:
    """Invoke the SageMaker-hosted LLM with the formatted prompt."""
    llm = LLMInferenceSagemakerEndpoint(
        endpoint_name=settings.SAGEMAKER_ENDPOINT_INFERENCE,
        inference_component_name=None,
    )
    answer = InferenceExecutor(llm, query, context).execute()
    return answer


@opik.track
def rag(query: str) -> str:
    """Execute the full RAG pipeline: retrieve, rerank, generate.

    Args:
        query: The user's natural-language question.

    Returns:
        The generated answer string.
    """
    retriever = ContextRetriever(mock=False)
    documents = retriever.search(query, k=3)
    context = EmbeddedChunk.to_context(documents)

    answer = call_llm_service(query, context)

    opik_context.update_current_trace(
        tags=["rag"],
        metadata={
            "model_id": settings.HF_MODEL_ID,
            "embedding_model_id": settings.TEXT_EMBEDDING_MODEL_ID,
            "temperature": settings.TEMPERATURE_INFERENCE,
        },
    )

    return answer


@app.post("/rag", response_model=QueryResponse)
async def rag_endpoint(request: QueryRequest):
    """Handle RAG inference requests.

    Accepts a JSON body with a `query` field and returns the
    LLM-generated answer augmented with retrieved context.
    """
    try:
        answer = rag(query=request.query)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
