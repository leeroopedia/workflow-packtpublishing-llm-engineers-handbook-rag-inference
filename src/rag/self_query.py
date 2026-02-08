"""
Self-query metadata extraction step.

Uses GPT-4o-mini to parse out the author's name from a natural-language query
so that subsequent vector searches can be filtered by author.
"""

import opik
from langchain_openai import ChatOpenAI
from loguru import logger

from src.domain.queries import Query
from src.settings import settings

from .base import RAGStep
from .prompt_templates import SelfQueryTemplate


class SelfQuery(RAGStep):
    """Extract author metadata from the user query using an LLM."""

    @opik.track(name="SelfQuery.generate")
    def generate(self, query: Query) -> Query:
        """Parse author_full_name from the query content.

        Args:
            query: The incoming user query.

        Returns:
            The query enriched with author_id and author_full_name if found.
        """
        if self._mock:
            return query

        prompt = SelfQueryTemplate().create_template()
        model = ChatOpenAI(
            model=settings.OPENAI_MODEL_ID,
            api_key=settings.OPENAI_API_KEY,
            temperature=0,
        )

        chain = prompt | model
        response = chain.invoke({"question": query.content})
        user_full_name = response.content.strip("\n ")

        if user_full_name == "none":
            return query

        # Store the extracted name directly on the query
        query.author_full_name = user_full_name

        return query
