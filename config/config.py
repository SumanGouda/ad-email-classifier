from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

raw_data_folder = PROJECT_ROOT / "data" / "raw"
processed_data_folder = PROJECT_ROOT / "data" / "processed"
artifacts_folder = PROJECT_ROOT / "artifacts"

csv_filename = "train.csv"        # the file processed in this run
train_filename = "train.csv"     # the file the vocab is fitted on

text_columns = "text"            # Input feature
target_column = "category_id"    # Target feature

val_size = 0.2                   # Percentage of the training data to use for validation
min_freq = 2
max_len_percentile = 99

# ---- model (change the algorithm with "rnn_type": "simple_rnn" | "lstm" | "gru") ----
model_params = {
    "rnn_type": "simple_rnn",      # change this to "lstm" or "gru" to use a different RNN layer
    "rnn_units": [32, 32],         # one entry per stacked layer
    "bidirectional": True,
    "embedding_dim": 100,
    "spatial_dropout": 0.2,
    "rnn_dropout": 0.2,
    "recurrent_dropout": 0.0,      # > 0 disables the fast cuDNN kernel for LSTM/GRU
    "final_dropout": 0.3,
    "l2": 1e-4,
}

training_params = {
    "learning_rate": 1e-3,
    "clipnorm": 1.0,
    "batch_size": 64,
    "epochs": 30,
    "early_stopping_patience": 4,
    "lr_reduce_factor": 0.5,
    "lr_reduce_patience": 2,
    "min_lr": 1e-5,
}

# ---- MLflow tracking ----
mlflow_tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"   # run history (.db is created automatically)
mlflow_artifact_uri = (PROJECT_ROOT / "mlartifacts").as_uri()                  # where logged files are stored
mlflow_experiment_name = "ad_email_classifier"

# ---- classes (label id -> readable name) ----
class_names = {0: "forum", 1: "promotions", 2: "social_media", 3: "spam", 4: "updates", 5: "verify_code"}

# ---- serving (how the backend loads the model) ----
serving_backend = "file"   # "file" = local .keras + vocab.json (later: "mlflow")
