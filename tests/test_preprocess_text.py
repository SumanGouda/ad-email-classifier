import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from core import preprocess_text as pt
from utils import preprocess_text_helper as h

WORDS = {c: [f"w{c}{k}" for k in range(5)] for c in range(6)}  # disjoint words per class


def make_train_csv(folder):
    """120 unique 2-word emails (20 per class) plus 6 exact duplicates."""
    df = pd.DataFrame([{"id": f"{c}_{i}", "text": f"{a} {b}", "category_id": c}
                       for c in WORDS for i, (a, b) in enumerate(permutations(WORDS[c], 2))])
    pd.concat([df, df.iloc[:6]]).to_csv(folder / "train.csv", index=False)
    return df


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Point the pipeline at a temporary folder so real data is never touched."""
    processed = tmp_path / "processed"
    processed.mkdir()
    settings = {
        "processed_data_folder": processed, "VOCAB_PATH": tmp_path / "artifacts" / "vocab.json",
        "RUN_LOG": processed / "metadata" / "run_log.json", "train_filename": "train.csv",
        "csv_filename": "train.csv", "text_columns": "text", "target_column": "category_id",
        "val_size": 0.2, "RANDOM_STATE": 0, "min_freq": 2, "max_len_percentile": 99,
    }
    for name, value in settings.items():
        monkeypatch.setattr(pt, name, value)
    return processed


# ---------- main(): training file ----------

def test_fit_run_dedupes_splits_and_saves_vocab(env):
    make_train_csv(env)
    out = pt.main("train.csv")

    assert (len(out["train_df"]), len(out["val_df"])) == (96, 24)            # 126 rows - 6 duplicates, 80/20
    assert not set(out["train_df"]["cleaned_text"]) & set(out["val_df"]["cleaned_text"])
    assert np.bincount(out["y_val"]).tolist() == [4] * 6                      # stratified
    assert out["X_train"].shape == (96, out["max_len"]) and out["X_train"].dtype == np.int32
    assert out["X_val"].shape == (24, out["max_len"])

    saved_vocab, saved_len = h.load_vocab(pt.VOCAB_PATH)
    assert saved_vocab == out["vocab"] and saved_len == out["max_len"]
    runs = json.loads(pt.RUN_LOG.read_text())
    assert [r["mode"] for r in runs] == ["fit"] and runs[0]["duplicates_removed"] == 6


def test_text_columns_can_be_a_list(env, monkeypatch):
    df = make_train_csv(env)
    pd.read_csv(env / "train.csv").assign(subject=lambda d: d["text"].str.split().str[0],
                                          body=lambda d: d["text"].str.split().str[1]).drop(columns="text").to_csv(env / "train.csv", index=False)
    monkeypatch.setattr(pt, "text_columns", ["subject", "body"])
    out = pt.main("train.csv")
    assert set(out["train_df"]["cleaned_text"]) <= set(df["text"])            # subject + " " + body


# ---------- main(): any other file ----------

def test_encode_run_reuses_saved_vocab_and_keeps_every_row(env):
    make_train_csv(env)
    fitted = pt.main("train.csv")

    rows = [WORDS[0][0] + " " + WORDS[0][1]] * 2 + ["zebra quantum", None]   # duplicate, unseen words, missing text
    pd.DataFrame({"id": list("abcd"), "text": rows}).to_csv(env / "test.csv", index=False)
    out = pt.main("test.csv")

    assert out["X"].shape == (4, fitted["max_len"]) and len(out["df"]) == 4   # nothing dropped
    assert out["y"] is None                                                   # no label column
    assert out["vocab"] == fitted["vocab"] and out["max_len"] == fitted["max_len"]
    assert out["X"][2].tolist() == [1, 1]                                     # unseen words -> <unk>
    assert out["X"][3].tolist() == [0, 0]                                     # missing text -> all padding
    assert [r["mode"] for r in json.loads(pt.RUN_LOG.read_text())] == ["fit", "encode"]


def test_encode_run_returns_labels_when_present(env):
    make_train_csv(env)
    pt.main("train.csv")
    pd.DataFrame({"text": ["w00 w01", "w10 w11"], "category_id": [0, 1]}).to_csv(env / "test.csv", index=False)
    assert pt.main("test.csv")["y"].tolist() == [0, 1]


def test_errors_return_none(env, capsys):
    assert pt.main("missing.csv") is None
    assert "not found" in capsys.readouterr().out

    pd.DataFrame({"text": ["w00 w01"]}).to_csv(env / "test.csv", index=False)
    assert pt.main("test.csv") is None                                        # no vocab fitted yet
    assert "vocab" in capsys.readouterr().out


# ---------- helpers ----------

def test_build_vocab_layout():
    vocab = h.build_vocab([["a", "a", "b"], ["a", "c", "c"]], min_freq=2)
    assert vocab["<pad>"] == 0 and vocab["<unk>"] == 1
    assert [vocab[t] for t in h.PROTECTED] == list(range(2, 11))
    assert "b" not in vocab and {"a", "c"} <= set(vocab)


def test_encode_pads_truncates_and_maps_unknown():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}
    assert h.encode(["a", "zzz"], vocab, 4) == [2, 1, 0, 0]
    assert h.encode(["a", "b", "c", "a", "b", "c"], vocab, 4) == [2, 3, 3, 4]  # head 2 + tail 2


def test_encode_batch_and_unk_rate():
    vocab = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    X = h.encode_batch([["a"], ["zzz", "b"], []], vocab, 3)
    assert X.shape == (3, 3) and X.dtype == np.int32
    assert h.unk_rate(X) == round(1 / 3, 4)
    assert h.encode_batch([], vocab, 3).shape == (0, 3)


def test_append_run_record_creates_then_appends(tmp_path):
    path = tmp_path / "metadata" / "log.json"
    h.append_run_record(path, {"n": 1})
    h.append_run_record(path, {"n": 2})
    runs = json.loads(path.read_text())
    assert [r["n"] for r in runs] == [1, 2] and all("timestamp" in r for r in runs)
