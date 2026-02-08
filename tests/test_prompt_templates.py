"""Tests for RAG prompt templates."""

from src.rag.prompt_templates import QueryExpansionTemplate, SelfQueryTemplate


def test_query_expansion_template():
    """QueryExpansionTemplate should produce a PromptTemplate with the right variables."""
    template = QueryExpansionTemplate()
    prompt = template.create_template(expand_to_n=3)
    assert "question" in prompt.input_variables
    assert template.separator == "#next-question#"


def test_self_query_template():
    """SelfQueryTemplate should produce a PromptTemplate with question variable."""
    template = SelfQueryTemplate()
    prompt = template.create_template()
    assert "question" in prompt.input_variables
