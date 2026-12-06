# Ad Email Classifier

6-class advertisement email classifier built with Keras (SimpleRNN / LSTM / GRU), MLflow experiment tracking and a pytest suite.

## Features

- **Text cleaning** with regexes that replace links, emails, percentages, durations, dates, times, money amounts and numbers with typed tokens (`url`, `email`, `percent`, `date`, `money_low` ...), plus Unicode normalization and repeated-character collapsing.
- **Word-level encoding**: the vocabulary is built from the training split only, with `<pad>=0` and `<unk>=1`, head+tail truncation and a `max_len` taken from a length percentile.
- **Leak-free pipeline**: duplicates are dropped before a stratified train/validation split. Any other file (e.g. a test set) is encoded with the saved vocabulary, never refitted.
- **Swappable model**: change one value (`rnn_type`) to switch between `simple_rnn`, `lstm` and `gru`.
- **MLflow tracking** (SQLite backend): parameters, per-epoch metrics, final metrics, the model and the vocab are logged for every run.
- **Tests** for each stage with pytest.

## Project structure

```
ad_email_classifier/
├── config/
│   └── config.py              # paths, preprocessing, model, training and MLflow settings
├── core/
│   ├── build_dataset.py       # raw CSV -> cleaned CSV + metadata JSON
│   ├── preprocess_text.py     # clean, split, encode (train: fit vocab; other files: reuse vocab)
│   └── build_model.py         # train, evaluate, save and track a model
├── utils/
│   ├── data_io_helper.py      # read_csv_to_dataframe, clean_dataframe
│   ├── preprocess_text_helper.py   # cleaning, tokenizing, vocab, encoding
│   ├── model_helper.py        # RNN registry, model builder, callbacks, tf.data
│   └── mlflow_helper.py       # MLflow setup and epoch logger
├── tests/
├── data/
│   ├── raw/                   # put the input CSV here (not tracked)
│   └── processed/             # generated (not tracked)
├── artifacts/                 # vocab.json and saved models (not tracked)
├── Makefile
├── pytest.ini
└── requirements.txt
```

## Setup

TensorFlow needs **Python 3.10 – 3.13** (Python 3.14 is not supported yet).

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Place your CSV in `data/raw/` and set the filename and column names in `config/config.py`:

| Setting | Meaning |
|---|---|
| `csv_filename` / `train_filename` | file processed in a run / file the vocab is fitted on |
| `text_columns` | text column (a string) or several columns (a list) |
| `target_column` | integer label column, `0 .. 5` |

The dataset is not included in this repository.

## Usage

```bash
python -m core.build_dataset     # raw -> processed CSV (+ metadata JSON)
python -m core.build_model       # preprocess, train and track in MLflow
python -m pytest tests           # run the tests
mlflow ui --backend-store-uri sqlite:///mlflow.db   # view runs at http://127.0.0.1:5000
```

With `make` installed: `make install`, `make dataset`, `make train`, `make test`, `make ui`.

To try another algorithm, change `"rnn_type"` in `model_params` (`config/config.py`) to `"lstm"` or `"gru"` and train again. Hyperparameters live in `model_params` and `training_params`.

## Outputs

- `artifacts/vocab.json`: vocabulary and `max_len`
- `artifacts/model_<rnn_type>.keras`: latest model per algorithm (overwritten on re-run)
- `mlflow.db`, `mlartifacts/`: full run history, with a copy of each run's model and vocab

## Results

Add your numbers from the MLflow UI here.

| Model | Validation accuracy | Epochs | Train time |
|---|---|---|---|
| SimpleRNN | | | |
| LSTM | | | |
| GRU | | | |

## Tech stack

Python, TensorFlow/Keras, pandas, scikit-learn, MLflow, pytest.
