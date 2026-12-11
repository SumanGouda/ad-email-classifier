import sys
from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from core import predict as pr  # noqa: E402
from utils import preprocess_text_helper as h  # noqa: E402

VOCAB = {"<pad>": 0, "<unk>": 1, "url": 2, "sale": 3, "hello": 4}
MAX_LEN, NUM_CLASSES = 6, 6


def tiny_model(max_len=MAX_LEN):
    keras.utils.set_random_seed(0)
    return keras.Sequential([
        keras.Input((max_len,)),
        keras.layers.Embedding(len(VOCAB), 4, mask_zero=True),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])


@pytest.fixture
def files(tmp_path):
    """A tiny saved model + vocab, so no real training artifacts are needed."""
    model_path, vocab_path = tmp_path / "model_simple_rnn.keras", tmp_path / "vocab.json"
    tiny_model().save(model_path)
    h.save_vocab(VOCAB, MAX_LEN, vocab_path)
    return model_path, vocab_path


@pytest.fixture
def predictor(files):
    return pr.Predictor.from_artifacts(*files)


def test_output_format(predictor):
    out = predictor.predict(["Big SALE at http://x.com", "hello"])
    assert len(out) == 2
    for item in out:
        assert set(item) == {"label", "name", "confidence", "probabilities"}
        assert isinstance(item["label"], int) and 0 <= item["label"] < NUM_CLASSES
        assert item["name"] == pr.class_names[item["label"]]
        assert len(item["probabilities"]) == NUM_CLASSES
        assert sum(item["probabilities"]) == pytest.approx(1, abs=1e-3)
        assert item["label"] == int(np.argmax(item["probabilities"]))
        assert item["confidence"] == pytest.approx(max(item["probabilities"]), abs=1e-3)


def test_same_pipeline_as_training(predictor):
    # feeding the model by hand with the training helpers must give the same probabilities
    text = "Big SALE at http://x.com"
    X = h.encode_batch([h.tokenize(h.clean_email_text(text))], VOCAB, MAX_LEN)
    expected = predictor.model.predict(X, verbose=0)[0]

    got = predictor.predict([text])[0]["probabilities"]

    assert got == pytest.approx(expected, abs=1e-3)


def test_batch_matches_single_and_keeps_order(predictor):
    a, b = "Big SALE at http://x.com", "hello"

    together = predictor.predict([a, b])

    assert together[0]["probabilities"] == pytest.approx(predictor.predict([a])[0]["probabilities"], abs=1e-4)
    assert together[1]["probabilities"] == pytest.approx(predictor.predict([b])[0]["probabilities"], abs=1e-4)


def test_edge_inputs(predictor):
    assert predictor.predict([]) == []
    assert len(predictor.predict([float("nan"), ""])) == 2     # missing / empty text is still scored
    with pytest.raises(TypeError):
        predictor.predict("a single string, not a list")


def test_model_and_vocab_mismatch_is_rejected(files, tmp_path):
    model_path, _ = files
    bad_vocab = tmp_path / "other_vocab.json"
    h.save_vocab(VOCAB, MAX_LEN + 3, bad_vocab)               # a vocab from a different run

    with pytest.raises(ValueError, match="different training runs"):
        pr.Predictor.from_artifacts(model_path, bad_vocab)


def test_missing_files_are_reported(files, tmp_path):
    model_path, vocab_path = files
    with pytest.raises(FileNotFoundError):
        pr.Predictor.from_artifacts(tmp_path / "nope.keras", vocab_path)
    with pytest.raises(FileNotFoundError):
        pr.Predictor.from_artifacts(model_path, tmp_path / "nope.json")


def test_load_predictor_uses_the_configured_backend(files, tmp_path, monkeypatch):
    model_path, vocab_path = files
    monkeypatch.setattr(pr, "artifacts_folder", model_path.parent)
    monkeypatch.setattr(pr, "VOCAB_PATH", vocab_path)
    monkeypatch.setattr(pr, "model_params", {"rnn_type": "simple_rnn"})

    monkeypatch.setattr(pr, "serving_backend", "file")
    assert isinstance(pr.load_predictor(), pr.Predictor)

    monkeypatch.setattr(pr, "serving_backend", "mlflow")
    with pytest.raises(NotImplementedError):
        pr.load_predictor()
