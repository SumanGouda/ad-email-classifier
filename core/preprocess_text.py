import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_io_helper import read_csv_to_dataframe
from utils.preprocess_text_helper import (
    append_run_record, build_vocab, clean_email_text, encode_batch,
    load_vocab, save_vocab, tokenize, unk_rate,
)
from config.config import (
    processed_data_folder, artifacts_folder, csv_filename, train_filename,
    text_columns, target_column, val_size, min_freq, max_len_percentile,
)
RANDOM_STATE = 42
VOCAB_PATH = artifacts_folder / "vocab.json"
RUN_LOG = artifacts_folder / "metadata_preprocess_text.json"


def _fit_on_train(df, name: str) -> dict | None:
    """Training file: dedupe, split into train/val, fit the vocab and max_len, save them."""
    if target_column not in df.columns:
        print(f"Error: label column '{target_column}' not found in '{name}'.")
        return None

    n_in = len(df)
    df = df.drop_duplicates(subset="cleaned_text").reset_index(drop=True)
    train_df, val_df = train_test_split(df, test_size=val_size, stratify=df[target_column], random_state=RANDOM_STATE)
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    train_tok, val_tok = (d["cleaned_text"].map(tokenize) for d in (train_df, val_df))
    vocab = build_vocab(train_tok, min_freq=min_freq)
    train_lens = train_tok.map(len)
    max_len = int(np.percentile(train_lens, max_len_percentile))
    X_train, X_val = (encode_batch(t, vocab, max_len) for t in (train_tok, val_tok))
    save_vocab(vocab, max_len, VOCAB_PATH)
    report = {
        "mode": "fit", "file": name, "text_columns": text_columns, "target_column": target_column,
        "rows_in": n_in, "duplicates_removed": n_in - len(df),
        "rows": {"train": len(train_df), "val": len(val_df)},
        "vocab_size": len(vocab), "min_freq": min_freq,
        "max_len": max_len, "max_len_percentile": max_len_percentile,
        "train_truncated_share": round(float((train_lens > max_len).mean()), 4),
        "unk_rate_val": unk_rate(X_val),
    }
    append_run_record(RUN_LOG, report)
    print(f"[fit] vocab size: {len(vocab)} | max_len: {max_len}")
    print(f"[fit] shapes: train {X_train.shape}, val {X_val.shape} | val unk rate: {report['unk_rate_val']}")
    return {
        "X_train": X_train, "y_train": train_df[target_column].to_numpy(),
        "X_val": X_val, "y_val": val_df[target_column].to_numpy(),
        "vocab": vocab, "max_len": max_len, "train_df": train_df, "val_df": val_df,
    }


def _encode_with_saved_vocab(df, name: str) -> dict | None:
    """Any other file (e.g. test): reuse the saved vocab and max_len; no rows are dropped."""
    if not VOCAB_PATH.exists():
        print(f"Error: no vocab at '{VOCAB_PATH}'. Run this script on the training file "
              f"('{train_filename}') first.")
        return None
    vocab, max_len = load_vocab(VOCAB_PATH)
    X = encode_batch(df["cleaned_text"].map(tokenize), vocab, max_len)
    y = df[target_column].to_numpy() if target_column in df.columns else None
    report = {
        "mode": "encode", "file": name, "text_columns": text_columns,
        "labeled": y is not None, "rows": len(df), "vocab_size": len(vocab),
        "max_len": max_len, "unk_rate": unk_rate(X),
    }
    append_run_record(RUN_LOG, report)
    print(f"[encode] {name}: shape {X.shape} | labeled: {y is not None} | unk rate: {report['unk_rate']}")
    return {"X": X, "y": y, "df": df, "vocab": vocab, "max_len": max_len}


def main(csv_name: str | None = None) -> dict | None:
    """Clean, tokenize and encode ONE processed CSV and return the data.

    The training file (config `train_filename`) fits and saves the vocab and splits into train/val.
    Any other file is encoded with that saved vocab.
    """
    name = csv_name or csv_filename
    src = processed_data_folder / name
    if not src.exists():
        print(f"Error: processed file not found at '{src}'. Run build_dataset.py first.")
        return None
    df = read_csv_to_dataframe(src, has_header=True)
    cols = [text_columns] if isinstance(text_columns, str) else list(text_columns)
    joined = df[cols[0]] if len(cols) == 1 else df[cols].fillna("").astype(str).agg(" ".join, axis=1)
    df["cleaned_text"] = joined.map(clean_email_text)
    if name == train_filename:
        return _fit_on_train(df, name)
    return _encode_with_saved_vocab(df, name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

    r"""
    can run both file without editing the config file.
    python core\preprocess_text.py train.csv
    python core\preprocess_text.py test.csv
    
    train = main("train.csv")
    X_train, y_train = train["X_train"], train["y_train"]

    test = main("test.csv")
    X_test = test["X"]
    """
