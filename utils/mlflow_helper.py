"""MLflow helpers: tracking setup and a Keras callback that logs metrics every epoch."""
import mlflow
from tensorflow.keras import callbacks


def setup_mlflow(tracking_uri: str, experiment_name: str, artifact_uri: str | None = None) -> None:
    """Point MLflow at the tracking database; a new experiment stores its artifacts under artifact_uri."""
    mlflow.set_tracking_uri(tracking_uri)
    if artifact_uri and mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_uri)
    mlflow.set_experiment(experiment_name)


def log_settings(prefix: str, settings: dict) -> None:
    """Log a settings dict as MLflow params named '<prefix>.<key>' (lists become strings)."""
    mlflow.log_params({f"{prefix}.{key}": value for key, value in settings.items()})


class MlflowEpochLogger(callbacks.Callback):
    """Log every metric Keras reports (loss, accuracy, val_*, learning_rate) after each epoch."""

    def on_epoch_end(self, epoch, logs=None):
        mlflow.log_metrics({k: float(v) for k, v in (logs or {}).items()}, step=epoch + 1)
