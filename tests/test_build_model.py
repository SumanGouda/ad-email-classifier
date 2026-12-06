import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pytest
import tensorflow as tf
from mlflow.tracking import MlflowClient
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from core import build_model as bm  # noqa: E402
from utils import mlflow_helper as mlh  # noqa: E402
from utils import model_helper as mh  # noqa: E402
from utils.preprocess_text_helper import save_vocab

# Keras 3 prints a harmless "destroy the mask" warning; test_padding_is_ignored proves masking works.
pytestmark = pytest.mark.filterwarnings("ignore:.*does not support masking.*")

VOCAB, MAX_LEN, CLASSES = 20, 6, 6
BASE_MODEL = {"rnn_type": "simple_rnn", "rnn_units": [8, 8], "bidirectional": True, "embedding_dim": 8,
              "spatial_dropout": 0.1, "rnn_dropout": 0.1, "recurrent_dropout": 0.0,
              "final_dropout": 0.1, "l2": 1e-4}
TRAINING = {"learning_rate": 1e-2, "clipnorm": 1.0, "batch_size": 16, "epochs": 2,
            "early_stopping_patience": 2, "lr_reduce_factor": 0.5, "lr_reduce_patience": 1, "min_lr": 1e-5}


def fake_data(n=60):
    """Small stand-in for the preprocessing result, with variable-length (padded) emails."""
    rng = np.random.default_rng(0)
    X = np.zeros((n, MAX_LEN), dtype=np.int32)
    for i, length in enumerate(rng.integers(2, MAX_LEN + 1, n)):
        X[i, :length] = rng.integers(2, VOCAB, length)
    y = np.arange(n) % CLASSES
    return {"X_train": X[:48], "y_train": y[:48], "X_val": X[48:], "y_val": y[48:],
            "vocab": {f"w{i}": i for i in range(VOCAB)}, "max_len": MAX_LEN}


def small_model(**overrides):
    return mh.build_rnn_model(VOCAB, MAX_LEN, CLASSES, **{**BASE_MODEL, **overrides})


def embedding_of(model):
    return next(l for l in model.layers if isinstance(l, layers.Embedding))


# ---------- model_helper ----------

@pytest.mark.parametrize("rnn_type, units, bidirectional", [
    ("simple_rnn", [8, 8], True), ("lstm", [8], False), ("gru", [8, 6, 4], True)])
def test_build_rnn_model_follows_the_settings(rnn_type, units, bidirectional):
    model = small_model(rnn_type=rnn_type, rnn_units=units, bidirectional=bidirectional)
    wrapper = layers.Bidirectional if bidirectional else mh.RNN_LAYERS[rnn_type]
    rnn = [l.forward_layer if bidirectional else l for l in model.layers if isinstance(l, wrapper)]

    assert all(isinstance(l, mh.RNN_LAYERS[rnn_type]) for l in rnn)
    assert [l.units for l in rnn] == units
    assert [l.return_sequences for l in rnn] == [True] * (len(units) - 1) + [False]
    assert embedding_of(model).input_dim == VOCAB and embedding_of(model).mask_zero
    assert model.output_shape == (None, CLASSES)
    probs = model.predict(fake_data()["X_val"], verbose=0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_build_rnn_model_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown rnn_type"):
        small_model(rnn_type="transformer")


@pytest.mark.parametrize("rnn_type", list(mh.RNN_LAYERS))
def test_padding_is_ignored(rnn_type):
    model = small_model(rnn_type=rnn_type)
    emb = embedding_of(model)
    X = fake_data()["X_val"].copy()
    X[:, 4:] = 0                                              # every row has padding
    base = model.predict(X, verbose=0)

    w = emb.get_weights()[0]
    w[0] += 5                                                 # change the <pad> vector
    emb.set_weights([w])
    np.testing.assert_allclose(model.predict(X, verbose=0), base, atol=1e-6)

    w[int(X[0, 0])] += 5                                      # control: change a real token's vector
    emb.set_weights([w])
    assert np.abs(model.predict(X, verbose=0) - base).max() > 1e-3


def test_make_dataset_batches_and_shuffle():
    X, y = np.arange(10).reshape(10, 1), np.arange(10)
    ordered = mh.make_dataset(X, y, 4)
    assert [len(b[1]) for b in ordered] == [4, 4, 2]
    assert np.concatenate([b[1].numpy() for b in ordered]).tolist() == list(range(10))

    shuffled = np.concatenate([b[1].numpy() for b in mh.make_dataset(X, y, 4, shuffle=True, seed=1)])
    assert sorted(shuffled.tolist()) == list(range(10)) and shuffled.tolist() != list(range(10))


def test_make_callbacks():
    stop, reduce = mh.make_callbacks(patience=3, reduce_factor=0.5, reduce_patience=1, min_lr=1e-5)
    assert stop.patience == 3 and stop.restore_best_weights
    assert reduce.factor == 0.5 and reduce.patience == 1


# ---------- mlflow_helper ----------

def test_mlflow_helpers_log_params_and_epoch_metrics(tmp_path):
    uri, artifact_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}", (tmp_path / "mlartifacts").as_uri()
    mlh.setup_mlflow(uri, "helper_test", artifact_uri)
    with mlflow.start_run() as run:
        mlh.log_settings("model", {"rnn_type": "lstm", "rnn_units": [8, 8]})
        logger = mlh.MlflowEpochLogger()
        logger.on_epoch_end(0, {"loss": np.float32(0.5), "val_loss": 0.4})
        logger.on_epoch_end(1, {"loss": 0.3, "val_loss": 0.35})

    client = MlflowClient(tracking_uri=uri)
    assert client.get_experiment_by_name("helper_test").artifact_location == artifact_uri
    assert client.get_run(run.info.run_id).data.params == {"model.rnn_type": "lstm", "model.rnn_units": "[8, 8]"}
    history = client.get_metric_history(run.info.run_id, "val_loss")
    assert [(m.step, round(m.value, 2)) for m in history] == [(1, 0.4), (2, 0.35)]


# ---------- build_model.main() ----------

@pytest.fixture
def env(tmp_path, monkeypatch):
    """Fake the preprocessing result and point every output (models, MLflow) at a temporary folder."""
    artifacts, vocab_path = tmp_path / "artifacts", tmp_path / "vocab.json"
    save_vocab(fake_data()["vocab"], MAX_LEN, vocab_path)
    settings = {
        "artifacts_folder": artifacts, "VOCAB_PATH": vocab_path,
        "preprocess_main": lambda name: fake_data(), "train_filename": "train.csv", "RANDOM_STATE": 0,
        "model_params": BASE_MODEL, "training_params": TRAINING,
        "mlflow_tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "mlflow_artifact_uri": (tmp_path / "mlartifacts").as_uri(),
        "mlflow_experiment_name": "test_experiment",
    }
    for name, value in settings.items():
        monkeypatch.setattr(bm, name, value)
    return artifacts


@pytest.mark.parametrize("rnn_type", ["simple_rnn", "lstm", "gru"])
def test_main_trains_saves_and_tracks_the_run(env, monkeypatch, rnn_type):
    monkeypatch.setattr(bm, "model_params", {**BASE_MODEL, "rnn_type": rnn_type})
    out = bm.main()
    report = out["report"]

    model_file = env / f"model_{rnn_type}.keras"
    assert model_file.exists()
    X_val = fake_data()["X_val"]
    reloaded = tf.keras.models.load_model(model_file)
    np.testing.assert_allclose(reloaded.predict(X_val, verbose=0), out["model"].predict(X_val, verbose=0), atol=1e-5)
    assert report["parameters"] == out["model"].count_params()
    assert 1 <= report["epochs_run"] <= TRAINING["epochs"] and 0 <= report["val_accuracy"] <= 1

    client = MlflowClient(tracking_uri=bm.mlflow_tracking_uri)
    run = client.get_run(report["run_id"])
    assert run.info.status == "FINISHED" and run.info.run_name == rnn_type
    assert run.data.params["model.rnn_type"] == rnn_type
    assert run.data.params["data.vocab_size"] == str(VOCAB) and run.data.params["data.max_len"] == str(MAX_LEN)
    assert run.data.params["training.batch_size"] == str(TRAINING["batch_size"])
    assert run.data.metrics["final_val_accuracy"] == pytest.approx(report["val_accuracy"], abs=1e-4)
    assert len(client.get_metric_history(report["run_id"], "val_loss")) == report["epochs_run"]
    assert {a.path for a in client.list_artifacts(report["run_id"])} == {model_file.name, "vocab.json"}


def test_failed_training_marks_the_run_failed(env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(bm, "make_callbacks", boom)
    with pytest.raises(RuntimeError, match="boom"):
        bm.main()
    client = MlflowClient(tracking_uri=bm.mlflow_tracking_uri)
    (run,) = client.search_runs([client.get_experiment_by_name(bm.mlflow_experiment_name).experiment_id])
    assert run.info.status == "FAILED"


def test_main_returns_none_when_preprocessing_fails(env, monkeypatch):
    monkeypatch.setattr(bm, "preprocess_main", lambda name: None)
    assert bm.main() is None
    assert not env.exists() and not (env.parent / "mlflow.db").exists()   # no model, no MLflow run


def test_main_rejects_non_contiguous_labels(env, monkeypatch, capsys):
    def bad_labels(name):
        d = fake_data()
        d["y_train"] = np.where(d["y_train"] == 5, 7, d["y_train"])
        return d

    monkeypatch.setattr(bm, "preprocess_main", bad_labels)
    assert bm.main() is None
    assert "labels must be" in capsys.readouterr().out
