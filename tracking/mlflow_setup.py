import mlflow

def setup_mlflow(cfg: dict | None = None):
    mlflow.set_experiment("gridminer")
    mlflow.set_tag("stage", "M0")
