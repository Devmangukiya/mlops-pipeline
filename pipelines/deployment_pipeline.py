import os
from zenml import pipeline

from pipelines.training_pipeline import ml_pipeline
from steps.dynamic_importer import dynamic_importer
from steps.predictor import predictor


@pipeline
def continuous_deployment_pipeline():
    """
    Windows-safe pipeline:
    - Train model
    - Log to MLflow
    - NO deployment step
    """

    ml_pipeline()


@pipeline(enable_cache=False)
def inference_pipeline():
    """
    Inference pipeline expects MLflow to be served MANUALLY
    """

    batch_data = dynamic_importer()

    # predictor should load model via MLflow model URI
    predictor(
        input_data=batch_data
    )
