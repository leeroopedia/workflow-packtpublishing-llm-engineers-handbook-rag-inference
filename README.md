# RAG Inference Pipeline

> Serve a fine-tuned LLM through a FastAPI endpoint augmented with Retrieval-Augmented Generation (RAG) using Qdrant vector search and AWS SageMaker inference.

## Overview

### What is this?

This project implements a production-ready RAG (Retrieval-Augmented Generation) inference pipeline. When a user sends a question, the system retrieves relevant content from a vector database, ranks it by relevance, and feeds it as context to a fine-tuned large language model hosted on AWS SageMaker. The result is a grounded, context-aware answer.

### Why use this?

Without RAG, LLMs can only rely on their training data, which may be outdated or missing domain-specific knowledge. This pipeline bridges that gap by dynamically fetching the most relevant information at query time. It combines:

- **Self-query metadata extraction** — automatically identifies the author mentioned in a query for filtered search
- **Query expansion** — generates multiple reformulations to improve recall
- **Multi-category vector search** — searches posts, articles, and repositories in parallel
- **Cross-encoder reranking** — selects the most relevant results with higher accuracy than vector similarity alone

### When to use this?

Use this pipeline when you need to:

- Serve a fine-tuned LLM with access to a curated knowledge base
- Build a personalized content generation system scoped to specific authors
- Deploy a RAG-augmented API endpoint for production use

**Example use cases:**
- Generate LinkedIn posts in an author's writing style using their published content as context
- Answer technical questions grounded in a specific repository's documentation
- Create articles that reference and build upon existing blog posts

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running [Qdrant](https://qdrant.tech/) instance (local or cloud) with embedded chunks populated
- An [OpenAI API key](https://platform.openai.com/) (for self-query and query expansion steps)
- An AWS SageMaker endpoint with the fine-tuned model deployed (for LLM generation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-packtpublishing-llm-engineers-handbook-rag-inference.git
cd workflow-packtpublishing-llm-engineers-handbook-rag-inference
pip install -r requirements.txt
```

### Configuration

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

### Basic Usage

**Start the API server:**

```bash
python scripts/serve.py
```

**Send a query:**

```bash
curl -X POST http://localhost:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "Write a LinkedIn post about advanced RAG techniques"}'
```

**Test retrieval only (no LLM generation):**

```bash
python scripts/test_retrieval.py --query "How does RAG work with vector databases?"
```

---

## Project Structure

```
workflow-packtpublishing-llm-engineers-handbook-rag-inference/
├── README.md
├── requirements.txt
├── .env.example                  # Template for environment variables
├── .gitignore
├── config/
│   └── default.yaml              # Reference configuration with defaults
├── src/
│   ├── __init__.py
│   ├── settings.py               # Centralized settings (pydantic-settings)
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py                # FastAPI application with /rag endpoint
│   │   └── observability.py      # Opik/Comet ML tracing setup
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── base.py               # Abstract base classes for RAG steps
│   │   ├── prompt_templates.py   # LangChain prompt templates
│   │   ├── self_query.py         # Step 2: Author metadata extraction
│   │   ├── query_expansion.py    # Step 3: Query reformulation
│   │   ├── embedding_dispatcher.py  # Query vectorization
│   │   ├── retriever.py          # Step 4: Parallel vector search orchestrator
│   │   └── reranking.py          # Step 5: Cross-encoder reranking
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── sagemaker_endpoint.py # SageMaker endpoint client
│   │   └── executor.py           # Prompt formatting + LLM invocation
│   ├── deployment/
│   │   ├── __init__.py
│   │   ├── config.py             # SageMaker deployment config
│   │   ├── resource_manager.py   # Endpoint existence checks
│   │   └── sagemaker_deploy.py   # Deployment strategy implementation
│   ├── domain/
│   │   ├── __init__.py
│   │   ├── types.py              # DataCategory enum
│   │   ├── exceptions.py         # Custom exceptions
│   │   ├── inference.py          # Abstract Inference/DeploymentStrategy
│   │   ├── base_vector.py        # VectorBaseDocument (Qdrant CRUD)
│   │   ├── queries.py            # Query and EmbeddedQuery models
│   │   └── embedded_chunks.py    # EmbeddedChunk models (posts, articles, repos)
│   ├── db/
│   │   ├── __init__.py
│   │   └── qdrant.py             # Qdrant connection singleton
│   └── models/
│       ├── __init__.py
│       ├── singleton.py          # Thread-safe singleton metaclass
│       └── embeddings.py         # Embedding + CrossEncoder model loaders
├── scripts/
│   ├── serve.py                  # Start the FastAPI server
│   ├── deploy_model.py           # Deploy model to SageMaker
│   ├── test_retrieval.py         # Test retrieval pipeline standalone
│   └── test_inference.py         # Test full RAG + generation pipeline
└── tests/
    ├── __init__.py
    ├── test_domain.py            # Domain model unit tests
    └── test_prompt_templates.py  # Prompt template tests
```

**Why this structure?** This is an inference/serving workflow, so the codebase is organized around the request lifecycle: the `api/` layer receives requests, delegates to the `rag/` pipeline for retrieval, and uses the `inference/` module for LLM generation. The `deployment/` module handles the one-time SageMaker setup. Domain models and database access are separated into their own directories to keep concerns clean.

---

## Configuration

All settings are managed through environment variables (loaded from `.env`) using [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/). See `config/default.yaml` for a documented reference of all parameters.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `OPENAI_API_KEY` | API key for GPT-4o-mini (self-query + expansion) | *required* |
| `OPENAI_MODEL_ID` | OpenAI model for RAG helper steps | `gpt-4o-mini` |
| `HF_MODEL_ID` | HuggingFace model ID served on SageMaker | `mlabonne/TwinLlama-3.1-8B-DPO` |
| `QDRANT_DATABASE_HOST` | Qdrant host address | `localhost` |
| `QDRANT_DATABASE_PORT` | Qdrant port | `6333` |
| `USE_QDRANT_CLOUD` | Use Qdrant Cloud instead of local | `false` |
| `SAGEMAKER_ENDPOINT_INFERENCE` | SageMaker endpoint name | `twin` |
| `AWS_REGION` | AWS region for SageMaker | `eu-central-1` |
| `TEXT_EMBEDDING_MODEL_ID` | Embedding model for vector search | `sentence-transformers/all-MiniLM-L6-v2` |
| `RERANKING_CROSS_ENCODER_MODEL_ID` | Cross-encoder for reranking | `cross-encoder/ms-marco-MiniLM-L-4-v2` |
| `TEMPERATURE_INFERENCE` | LLM generation temperature | `0.01` |
| `MAX_NEW_TOKENS_INFERENCE` | Max tokens to generate | `150` |

---

## Detailed Usage

### Step-by-Step Pipeline Flow

The RAG inference pipeline executes 7 steps for each query:

1. **Model Deployment** (one-time setup): Deploy the fine-tuned model to SageMaker
   ```bash
   python scripts/deploy_model.py --endpoint-type model-based
   ```

2. **Self-Query Metadata Extraction**: GPT-4o-mini extracts the author's name from the query for filtered search

3. **Query Expansion**: The original query is expanded into 3 semantically diverse reformulations

4. **Parallel Vector Search**: Each expanded query searches 3 Qdrant collections (posts, articles, repositories) in parallel using `ThreadPoolExecutor`

5. **Cross-Encoder Reranking**: A cross-encoder model scores all retrieved chunks and selects the top-K most relevant

6. **Context Assembly + LLM Generation**: Reranked chunks are formatted into a context string and sent with the query to the SageMaker endpoint

7. **API Response**: The generated answer is returned as JSON

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/rag` | Submit a query and receive a RAG-augmented answer |

**Request body:**
```json
{"query": "Write a LinkedIn post about RAG systems"}
```

**Response body:**
```json
{"answer": "Here's a post about RAG systems..."}
```

### Running in Mock Mode

For testing without API keys or external services:

```bash
python scripts/test_retrieval.py --mock --query "Test query"
```

Mock mode skips LLM calls in the self-query and query expansion steps, passing queries through unchanged.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The project uses type hints throughout. Format with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
ruff format src/ scripts/ tests/
```

---

## References

- [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) — Source repository
- [Qdrant Documentation](https://qdrant.tech/documentation/) — Vector database
- [FastAPI Documentation](https://fastapi.tiangolo.com) — API framework
- [AWS SageMaker Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model.html) — Model serving
- [Opik (Comet ML)](https://www.comet.com/docs/opik/) — LLM observability

---

## License

This project is based on the [LLM Engineers Handbook](https://github.com/PacktPublishing/LLM-Engineers-Handbook) by Paul Iusztin and Maxime Labonne, published by Packt Publishing.
