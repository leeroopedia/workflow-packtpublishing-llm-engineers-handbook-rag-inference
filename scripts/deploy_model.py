#!/usr/bin/env python3
"""
Deploy the fine-tuned HuggingFace model to an AWS SageMaker endpoint.

This script creates (or updates) a SageMaker real-time inference endpoint
using the TGI (Text Generation Inference) container image.

Usage:
    python scripts/deploy_model.py
    python scripts/deploy_model.py --endpoint-type model-based
    python scripts/deploy_model.py --endpoint-type inference-component

Prerequisites:
    - AWS credentials configured (via .env or environment variables)
    - AWS_ARN_ROLE set to an IAM role with SageMaker permissions
    - The HuggingFace model accessible (public or with HUGGINGFACE_ACCESS_TOKEN)
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--endpoint-type",
        choices=["model-based", "inference-component"],
        default="model-based",
        help="SageMaker endpoint type (default: model-based)",
    )
    args = parser.parse_args()

    # Late imports so --help works without AWS dependencies
    from sagemaker.enums import EndpointType
    from sagemaker.huggingface import get_huggingface_llm_image_uri

    from src.deployment.config import hugging_face_deploy_config, model_resource_config
    from src.deployment.resource_manager import ResourceManager
    from src.deployment.sagemaker_deploy import DeploymentService, SagemakerHuggingfaceStrategy
    from src.settings import settings

    endpoint_type_map = {
        "model-based": EndpointType.MODEL_BASED,
        "inference-component": EndpointType.INFERENCE_COMPONENT_BASED,
    }
    endpoint_type = endpoint_type_map[args.endpoint_type]

    assert settings.AWS_ARN_ROLE is not None, "AWS_ARN_ROLE must be set in .env or environment."

    logger.info(
        f"Deploying model {settings.HF_MODEL_ID} with endpoint_type={endpoint_type}"
    )

    llm_image = get_huggingface_llm_image_uri("huggingface", version="2.2.0")

    resource_manager = ResourceManager()
    deployment_service = DeploymentService(resource_manager=resource_manager)

    SagemakerHuggingfaceStrategy(deployment_service).deploy(
        role_arn=settings.AWS_ARN_ROLE,
        llm_image=llm_image,
        config=hugging_face_deploy_config,
        endpoint_name=settings.SAGEMAKER_ENDPOINT_INFERENCE,
        endpoint_config_name=settings.SAGEMAKER_ENDPOINT_CONFIG_INFERENCE,
        gpu_instance_type=settings.GPU_INSTANCE_TYPE,
        resources=model_resource_config,
        endpoint_type=endpoint_type,
    )

    logger.info("Deployment complete!")


if __name__ == "__main__":
    main()
