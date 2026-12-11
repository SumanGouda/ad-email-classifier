"""Inference: raw email text in -> predicted class out.

The backend only depends on `Predictor.predict` and `load_predictor`, so how the model is
loaded (local files today, an MLflow model later) can change without touching the backend.
"""
from pathlib import Path

import numpy as np
from tensorflow import keras
from config.config import artifacts_folder, class_names, model_params, serving_backend
from utils.preprocess_text_helper import clean_email_text, encode_batch, load_vocab, tokenize

VOCAB_PATH = artifacts_folder / "vocab.json"


class Predictor:
    """Cleans, tokenizes and encodes raw texts exactly as in training, then runs the model."""

    def __init__(self, model: keras.Model, vocab: dict[str, int], max_len: int):
        if model.input_shape[1] != max_len:
            raise ValueError(
                f"Model expects sequences of length {model.input_shape[1]} but the vocab file "
                f"says max_len={max_len}. The model and vocab come from different training runs."
            )
        self.model, self.vocab, self.max_len = model, vocab, max_len

    @classmethod
    def from_artifacts(cls, model_path: str | Path, vocab_path: str | Path) -> "Predictor":
        for path in (model_path, vocab_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Missing '{path}'. Train the model first (core.build_model).")
        vocab, max_len = load_vocab(vocab_path)
        return cls(keras.models.load_model(model_path), vocab, max_len)

    def predict(self, texts: list[str]) -> list[dict]:
        """Return one {"label", "confidence", "probabilities"} dict per text, in the same order."""
        if isinstance(texts, str):
            raise TypeError("predict() expects a list of texts, e.g. predict([text]).")
        if len(texts) == 0:
            return []

        tokens = [tokenize(clean_email_text(t)) for t in texts]
        X = encode_batch(tokens, self.vocab, self.max_len)
        probs = self.model.predict(X, batch_size=256, verbose=0)

        labels = probs.argmax(axis=1)
        return [
            {
                "label": int(label),
                "name": class_names.get(int(label), str(label)),
                "confidence": round(float(p[label]), 4),
                "probabilities": [round(float(x), 4) for x in p],
            }
            for label, p in zip(labels, probs)
        ]


def load_predictor() -> Predictor:
    """Build the predictor chosen by `serving_backend` in the config."""
    if serving_backend == "file":
        model_path = artifacts_folder / f"model_{model_params['rnn_type']}.keras"
        return Predictor.from_artifacts(model_path, VOCAB_PATH)
    raise NotImplementedError(f"serving_backend '{serving_backend}' is not implemented yet.")
