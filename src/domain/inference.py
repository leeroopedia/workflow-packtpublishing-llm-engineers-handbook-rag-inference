"""Abstract base classes for deployment and inference strategies."""

from abc import ABC, abstractmethod


class DeploymentStrategy(ABC):
    """Interface for model deployment strategies."""

    @abstractmethod
    def deploy(self, model, endpoint_name: str, endpoint_config_name: str) -> None:
        pass


class Inference(ABC):
    """Interface for performing LLM inference against a served model."""

    def __init__(self):
        self.model = None

    @abstractmethod
    def set_payload(self, inputs, parameters=None):
        pass

    @abstractmethod
    def inference(self):
        pass
