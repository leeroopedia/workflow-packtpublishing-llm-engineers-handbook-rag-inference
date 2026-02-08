"""
SageMaker HuggingFace model deployment strategy.

Implements the strategy pattern for deploying HuggingFace models to
SageMaker inference endpoints with TGI (Text Generation Inference).
"""

import enum
from typing import Optional

from loguru import logger

try:
    import boto3
    from sagemaker.enums import EndpointType
    from sagemaker.huggingface import HuggingFaceModel
except ModuleNotFoundError:
    logger.warning("sagemaker not installed. Run 'pip install sagemaker' to enable deployment.")

from src.domain.inference import DeploymentStrategy
from src.settings import settings


class SagemakerHuggingfaceStrategy(DeploymentStrategy):
    """Deploy a HuggingFace model to SageMaker using the TGI container."""

    def __init__(self, deployment_service: "DeploymentService") -> None:
        self.deployment_service = deployment_service

    def deploy(
        self,
        role_arn: str,
        llm_image: str,
        config: dict,
        endpoint_name: str,
        endpoint_config_name: str,
        gpu_instance_type: str,
        resources: Optional[dict] = None,
        endpoint_type: enum.Enum = EndpointType.MODEL_BASED,
    ) -> None:
        """Initiate the deployment process.

        Args:
            role_arn: AWS IAM role ARN with SageMaker permissions.
            llm_image: URI for the TGI Docker image.
            config: Environment variables for the model container.
            endpoint_name: SageMaker endpoint name.
            endpoint_config_name: SageMaker endpoint configuration name.
            gpu_instance_type: EC2 instance type (e.g., ml.g5.2xlarge).
            resources: Optional resource requirements for multi-model endpoints.
            endpoint_type: MODEL_BASED or INFERENCE_COMPONENT_BASED.
        """
        logger.info("Starting deployment using SageMaker HuggingFace Strategy...")
        logger.info(
            f"Parameters: replicas={settings.COPIES}, gpus={settings.GPUS}, "
            f"instance_type={settings.GPU_INSTANCE_TYPE}"
        )
        try:
            self.deployment_service.deploy(
                role_arn=role_arn,
                llm_image=llm_image,
                config=config,
                endpoint_name=endpoint_name,
                endpoint_config_name=endpoint_config_name,
                gpu_instance_type=gpu_instance_type,
                resources=resources,
                endpoint_type=endpoint_type,
            )
            logger.info("Deployment completed successfully.")
        except Exception as e:
            logger.error(f"Error during deployment: {e}")
            raise


class DeploymentService:
    """Handles the actual SageMaker deployment lifecycle."""

    def __init__(self, resource_manager) -> None:
        self.sagemaker_client = boto3.client(
            "sagemaker",
            region_name=settings.AWS_REGION,
            aws_access_key_id=settings.AWS_ACCESS_KEY,
            aws_secret_access_key=settings.AWS_SECRET_KEY,
        )
        self.resource_manager = resource_manager

    def deploy(
        self,
        role_arn: str,
        llm_image: str,
        config: dict,
        endpoint_name: str,
        endpoint_config_name: str,
        gpu_instance_type: str,
        resources: Optional[dict] = None,
        endpoint_type: enum.Enum = EndpointType.MODEL_BASED,
    ) -> None:
        """Deploy a HuggingFace model to a SageMaker endpoint.

        Args:
            role_arn: IAM role ARN for SageMaker.
            llm_image: Docker image URI for the model.
            config: Model environment configuration.
            endpoint_name: Target endpoint name.
            endpoint_config_name: Endpoint configuration name.
            gpu_instance_type: GPU instance type.
            resources: Optional resource requirements.
            endpoint_type: Endpoint type enum.
        """
        try:
            if self.resource_manager.endpoint_config_exists(endpoint_config_name):
                logger.info(f"Endpoint config {endpoint_config_name} exists. Using it.")
            else:
                logger.info(f"Endpoint config {endpoint_config_name} does not exist.")

            self._prepare_and_deploy_model(
                role_arn=role_arn,
                llm_image=llm_image,
                config=config,
                endpoint_name=endpoint_name,
                update_endpoint=False,
                resources=resources,
                endpoint_type=endpoint_type,
                gpu_instance_type=gpu_instance_type,
            )
            logger.info(f"Model deployed to endpoint {endpoint_name}.")
        except Exception as e:
            logger.error(f"Failed to deploy model: {e}")
            raise

    @staticmethod
    def _prepare_and_deploy_model(
        role_arn: str,
        llm_image: str,
        config: dict,
        endpoint_name: str,
        update_endpoint: bool,
        gpu_instance_type: str,
        resources: Optional[dict] = None,
        endpoint_type: enum.Enum = EndpointType.MODEL_BASED,
    ) -> None:
        huggingface_model = HuggingFaceModel(
            role=role_arn,
            image_uri=llm_image,
            env=config,
        )
        huggingface_model.deploy(
            instance_type=gpu_instance_type,
            initial_instance_count=1,
            endpoint_name=endpoint_name,
            update_endpoint=update_endpoint,
            resources=resources,
            tags=[{"Key": "task", "Value": "model_task"}],
            endpoint_type=endpoint_type,
            container_startup_health_check_timeout=900,
        )
