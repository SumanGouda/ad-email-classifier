import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.preprocess_text import VOCAB_PATH, main as preprocess_main
from utils.mlflow_helper import MlflowEpochLogger, log_settings, setup_mlflow
from utils.model_helper import build_rnn_model, compile_model, make_callbacks, make_dataset
from config.config import (
    artifacts_folder, train_filename, min_freq, max_len_percentile, val_size,
    model_params, training_params, mlflow_tracking_uri, mlflow_artifact_uri, mlflow_experiment_name,
)
RANDOM_STATE = 42

def main() -> dict | None:
    """Preprocess the training file, build the model from the config, train it, save it, track it in MLflow."""
    data = preprocess_main(train_filename)
    if data is None:
        return None                                    # the preprocessing step already printed why

    X_train, y_train, X_val, y_val = data["X_train"], data["y_train"], data["X_val"], data["y_val"]
    classes = np.unique(y_train)
    num_classes = len(classes)
    if not np.array_equal(classes, np.arange(num_classes)):
        print(f"Error: labels must be the integers 0..{num_classes - 1}, found {classes.tolist()}.")
        return None

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    setup_mlflow(mlflow_tracking_uri, mlflow_experiment_name, mlflow_artifact_uri)

    model = build_rnn_model(len(data["vocab"]), data["max_len"], num_classes, **model_params)
    compile_model(model, training_params["learning_rate"], training_params["clipnorm"])
    model.summary()

    batch_size = training_params["batch_size"]
    train_ds = make_dataset(X_train, y_train, batch_size, shuffle=True, seed=RANDOM_STATE)
    val_ds = make_dataset(X_val, y_val, batch_size)

    with mlflow.start_run(run_name=model_params["rnn_type"]) as run:
        log_settings("model", model_params)
        log_settings("training", training_params)
        log_settings("data", {
            "file": train_filename, "min_freq": min_freq, "max_len_percentile": max_len_percentile,
            "val_size": val_size, "random_state": RANDOM_STATE, "vocab_size": len(data["vocab"]),
            "max_len": data["max_len"], "num_classes": num_classes,
            "train_rows": len(X_train), "val_rows": len(X_val),
        })
        mlflow.log_param("model.parameters", int(model.count_params()))

        start = time.time()
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=training_params["epochs"], verbose=2, shuffle=False,
            callbacks=[
                *make_callbacks(
                    training_params["early_stopping_patience"], training_params["lr_reduce_factor"],
                    training_params["lr_reduce_patience"], training_params["min_lr"]
                ), MlflowEpochLogger()
            ],
        )
        seconds = round(time.time() - start)

        val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)    # the weights that get saved
        hist = history.history
        best = int(np.argmin(hist["val_loss"]))
        model_path = artifacts_folder / f"model_{model_params['rnn_type']}.keras"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)

        report = {
            "run_id": run.info.run_id, "model_file": model_path.name,
            "parameters": int(model.count_params()), "epochs_run": len(hist["loss"]),
            "best_epoch": best + 1, "train_seconds": seconds,
            "train_accuracy_at_best_epoch": round(float(hist["accuracy"][best]), 4),
            "val_accuracy": round(float(val_accuracy), 4), "val_loss": round(float(val_loss), 4),
        }
        mlflow.log_metrics({
            "final_val_accuracy": float(val_accuracy), "final_val_loss": float(val_loss),
            "best_epoch": report["best_epoch"], "epochs_run": report["epochs_run"], "train_seconds": seconds,
        })
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(VOCAB_PATH))

    print(f"Saved {model_path} | val accuracy {report['val_accuracy']} | "
          f"epochs {report['epochs_run']} (best {report['best_epoch']}) | {seconds}s | run {run.info.run_id}")

    return {"model": model, "history": hist, "report": report}


if __name__ == "__main__":
    main()
