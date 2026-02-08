"""
Opik (Comet ML) observability configuration.

Configures distributed tracing for the RAG pipeline so that every
retrieval step, LLM call, and API request is captured and visible
in the Comet ML dashboard.
"""

import os

import opik
from loguru import logger
from opik.configurator.configure import OpikConfigurator

from src.settings import settings


def configure_opik() -> None:
    """Initialize Opik tracing if COMET_API_KEY is set."""
    if settings.COMET_API_KEY and settings.COMET_PROJECT:
        try:
            client = OpikConfigurator(api_key=settings.COMET_API_KEY)
            default_workspace = client._get_default_workspace()
        except Exception:
            logger.warning(
                "Default workspace not found. Setting workspace to None."
            )
            default_workspace = None

        os.environ["OPIK_PROJECT_NAME"] = settings.COMET_PROJECT
        opik.configure(
            api_key=settings.COMET_API_KEY,
            workspace=default_workspace,
            use_local=False,
            force=True,
        )
        logger.info("Opik configured successfully.")
    else:
        logger.warning(
            "COMET_API_KEY and COMET_PROJECT are not set. "
            "Set them to enable prompt monitoring with Opik (powered by Comet ML)."
        )
