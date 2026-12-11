from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---- paths ----
raw_data_folder = PROJECT_ROOT / "data" / "raw"
processed_data_folder = PROJECT_ROOT / "data" / "processed"
artifacts_folder = PROJECT_ROOT / "artifacts"

# ---- data ----
csv_filename = "train.csv"       # file processed in this run
train_filename = "train.csv"     # file the vocab is fitted on
text_columns = "text"
target_column = "category_id"
class_names = {0: "forum", 1: "promotions", 2: "social_media", 3: "spam", 4: "updates", 5: "verify_code"}

# ---- preprocessing ----
val_size = 0.2                   # fraction of training data
min_freq = 2
max_len_percentile = 99          # sets max_len from training text lengths

# ---- model ----
model_params = {
    "rnn_type": "simple_rnn",    # "simple_rnn" | "lstm" | "gru"
    "rnn_units": [32, 32],       # one entry per stacked layer
    "bidirectional": True,
    "embedding_dim": 100,
    "spatial_dropout": 0.2,
    "rnn_dropout": 0.2,
    "recurrent_dropout": 0.0,    # > 0 disables the fast cuDNN kernel
    "final_dropout": 0.3,
    "l2": 1e-4,
}

# ---- training ----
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

# ---- MLflow ----
mlflow_tracking_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
mlflow_artifact_uri = (PROJECT_ROOT / "mlartifacts").as_uri()
mlflow_experiment_name = "ad_email_classifier"

# ---- serving ----
serving_backend = "file"         # later: "mlflow"

# ---- Gmail ----
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
GMAIL_CREDENTIALS_PATH = PROJECT_ROOT / "credentials.json"
GMAIL_TOKEN_PATH = PROJECT_ROOT / "token.json"
GMAIL_QUERY = "-in:sent -in:drafts"
MAX_EMAILS = 50                  # None = entire mailbox
FETCH_CHUNK_SIZE = 100
