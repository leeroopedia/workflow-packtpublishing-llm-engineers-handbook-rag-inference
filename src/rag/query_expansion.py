"""
Query expansion step.

Generates multiple reformulations of the original query to improve
recall during vector similarity search.
"""

import opik
from langchain_openai import ChatOpenAI
from loguru import logger

from src.domain.queries import Query
from src.settings import settings

from .base import RAGStep
from .prompt_templates import QueryExpansionTemplate


class QueryExpansion(RAGStep):
    """Generate multiple query reformulations using an LLM."""

    @opik.track(name="QueryExpansion.generate")
    def generate(self, query: Query, expand_to_n: int = 3) -> list[Query]:
        """Expand a single query into multiple semantically similar queries.

        Args:
            query: The original user query.
            expand_to_n: Total number of queries to return (including original).

        Returns:
            List of Query objects: the original plus generated reformulations.
        """
        assert expand_to_n > 0, f"'expand_to_n' should be greater than 0. Got {expand_to_n}."

        if self._mock:
            return [query for _ in range(expand_to_n)]

        query_expansion_template = QueryExpansionTemplate()
        prompt = query_expansion_template.create_template(expand_to_n - 1)
        model = ChatOpenAI(
            model=settings.OPENAI_MODEL_ID,
            api_key=settings.OPENAI_API_KEY,
            temperature=0,
        )

        chain = prompt | model
        response = chain.invoke({"question": query.content})
        result = response.content

        queries_content = result.strip().split(query_expansion_template.separator)

        queries = [query]
        queries += [
            query.replace_content(stripped_content)
            for content in queries_content
            if (stripped_content := content.strip())
        ]

        return queries
