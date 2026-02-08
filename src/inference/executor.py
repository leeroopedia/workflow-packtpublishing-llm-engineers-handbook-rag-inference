"""
Inference executor that formats the prompt and invokes the LLM.

Combines the user query with retrieved context into a prompt, then
sends it to the SageMaker endpoint for generation.
"""

from __future__ import annotations

from src.domain.inference import Inference
from src.settings import settings


class InferenceExecutor:
    """Wraps the inference call with prompt formatting.

    Args:
        llm: An Inference implementation (e.g., LLMInferenceSagemakerEndpoint).
        query: The user's question.
        context: Retrieved context from the RAG pipeline.
        prompt: Optional custom prompt template with {query} and {context} placeholders.
    """

    def __init__(
        self,
        llm: Inference,
        query: str,
        context: str | None = None,
        prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.query = query
        self.context = context if context else ""

        if prompt is None:
            self.prompt = """
You are a content creator. Write what the user asked you to while using the provided context as the primary source of information for the content.
User query: {query}
Context: {context}
            """
        else:
            self.prompt = prompt

    def execute(self) -> str:
        """Format the prompt and execute inference.

        Returns:
            The generated text from the LLM.
        """
        self.llm.set_payload(
            inputs=self.prompt.format(query=self.query, context=self.context),
            parameters={
                "max_new_tokens": settings.MAX_NEW_TOKENS_INFERENCE,
                "repetition_penalty": 1.1,
                "temperature": settings.TEMPERATURE_INFERENCE,
            },
        )
        answer = self.llm.inference()[0]["generated_text"]

        return answer
