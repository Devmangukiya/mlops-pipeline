import click
from rich import print

from pipelines.deployment_pipeline import (
    continuous_deployment_pipeline,
    inference_pipeline,
)

from zenml.integrations.mlflow.mlflow_utils import get_tracking_uri
from zenml.integrations.mlflow.model_deployers import MLFlowModelDeployer


@click.command()
@click.option(
    "--stop-service",
    is_flag=True,
    default=False,
    help="Stop the prediction service (NOT supported on Windows daemon mode)",
)
def run_main(stop_service: bool):
    """
    Run the prices predictor deployment pipeline.

    NOTE:
    - Windows does NOT support ZenML daemon services.
    - MLflow serving must be done manually or in blocking mode.
    """

    model_name = "prices_predictor"

    # ------------------------------------------------------------------
    # STOP SERVICE (Windows-safe handling)
    # ------------------------------------------------------------------
    if stop_service:
        print(
            "[yellow]⚠️ Stop-service requested, but daemon services are NOT "
            "supported on Windows.\n"
            "If you started MLflow manually, stop it with CTRL+C."
        )
        return

    # ------------------------------------------------------------------
    # RUN CONTINUOUS DEPLOYMENT PIPELINE
    # ------------------------------------------------------------------
    print("[green]🚀 Running continuous deployment pipeline...")
    continuous_deployment_pipeline()

    # ------------------------------------------------------------------
    # RUN INFERENCE PIPELINE
    # ------------------------------------------------------------------
    print("[green]🚀 Running inference pipeline...")
    inference_pipeline()

    # ------------------------------------------------------------------
    # SHOW MLFLOW UI COMMAND
    # ------------------------------------------------------------------
    tracking_uri = get_tracking_uri()

    print(
        "\n[bold cyan]MLflow UI:[/bold cyan]\n"
        f"    mlflow ui --backend-store-uri \"{tracking_uri}\"\n"
    )

    # ------------------------------------------------------------------
    # MODEL SERVING INFO (Windows-safe)
    # ------------------------------------------------------------------
    model_deployer = MLFlowModelDeployer.get_active_model_deployer()

    services = model_deployer.find_model_server(
        pipeline_name="continuous_deployment_pipeline",
        pipeline_step_name="mlflow_model_deployer_step",
    )

    if services:
        service = services[0]
        print(
            "[bold yellow]⚠️ MLflow service detected in ZenML metadata.[/bold yellow]\n"
            "However, daemon-based serving does NOT work on Windows.\n\n"
            "[bold green]✅ Correct way to serve model on Windows:[/bold green]\n"
            "Run MLflow manually using:\n\n"
            f"    mlflow models serve -m \"{service.config.model_uri}\" "
            "-p 1234 --no-conda\n\n"
            "Then send inference requests to:\n"
            "    http://127.0.0.1:1234/invocations\n"
        )
    else:
        print(
            "[yellow]⚠️ No active MLflow services found.\n"
            "This is expected on Windows.\n"
            "Serve the model manually using MLflow CLI."
        )


if __name__ == "__main__":
    run_main()
