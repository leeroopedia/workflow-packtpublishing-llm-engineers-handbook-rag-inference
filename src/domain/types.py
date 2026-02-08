"""Data category enum used to route documents through the pipeline."""

from enum import StrEnum


class DataCategory(StrEnum):
    PROMPT = "prompt"
    QUERIES = "queries"
    POSTS = "posts"
    ARTICLES = "articles"
    REPOSITORIES = "repositories"
