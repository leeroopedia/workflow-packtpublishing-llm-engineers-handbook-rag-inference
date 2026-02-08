"""Tests for domain models."""

from src.domain.queries import Query
from src.domain.types import DataCategory


def test_query_from_str():
    """Query.from_str should strip whitespace and create a Query."""
    q = Query.from_str("  Hello world  \n")
    assert q.content == "Hello world"
    assert q.author_id is None
    assert q.author_full_name is None


def test_query_replace_content():
    """replace_content should return a new Query with updated content but same metadata."""
    q = Query.from_str("original")
    q.author_full_name = "John Doe"

    q2 = q.replace_content("replaced")
    assert q2.content == "replaced"
    assert q2.author_full_name == "John Doe"
    assert q2.id == q.id


def test_data_category_values():
    """DataCategory should contain the expected content types."""
    assert DataCategory.POSTS == "posts"
    assert DataCategory.ARTICLES == "articles"
    assert DataCategory.REPOSITORIES == "repositories"
    assert DataCategory.QUERIES == "queries"
