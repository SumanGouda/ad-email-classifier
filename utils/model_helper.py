"""Model-building helpers: pure functions that take parameters and return objects (no config import)."""
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models, optimizers, regularizers

# To support another recurrent layer, add one line here.
RNN_LAYERS = {"simple_rnn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}


def build_rnn_model(
    vocab_size: int, max_len: int, num_classes: int, *,
    rnn_type: str = "lstm", rnn_units=(32, 32), bidirectional: bool = True,
    embedding_dim: int = 100, spatial_dropout: float = 0.2, rnn_dropout: float = 0.2,
    recurrent_dropout: float = 0.0, final_dropout: float = 0.3, l2: float = 1e-4,
) -> models.Model:
    """Embedding -> stacked (bi)RNN layers -> Dense softmax. The layer type comes from `rnn_type`."""
    if rnn_type not in RNN_LAYERS:
        raise ValueError(f"Unknown rnn_type '{rnn_type}'. Choose from: {sorted(RNN_LAYERS)}")
    rnn_cls = RNN_LAYERS[rnn_type]

    stack = [
        layers.Input(shape=(max_len,), dtype="int32"),
        layers.Embedding(vocab_size, embedding_dim, mask_zero=True),
        layers.SpatialDropout1D(spatial_dropout),
    ]
    for i, units in enumerate(rnn_units):
        layer = rnn_cls(units, return_sequences=i < len(rnn_units) - 1,   # last layer returns one vector
                        dropout=rnn_dropout, recurrent_dropout=recurrent_dropout)
        stack.append(layers.Bidirectional(layer) if bidirectional else layer)
    stack += [
        layers.Dropout(final_dropout),
        layers.Dense(num_classes, activation="softmax", kernel_regularizer=regularizers.l2(l2)),
    ]
    return models.Sequential(stack)


def compile_model(model: models.Model, learning_rate: float, clipnorm: float) -> None:
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def make_callbacks(patience: int, reduce_factor: float, reduce_patience: int, min_lr: float) -> list:
    return [
        callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=reduce_factor,
                                    patience=reduce_patience, min_lr=min_lr),
    ]


def make_dataset(X, y, batch_size: int, shuffle: bool = False, seed: int | None = None) -> tf.data.Dataset:
    """In-memory arrays -> batched tf.data pipeline that prepares the next batch while training."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
