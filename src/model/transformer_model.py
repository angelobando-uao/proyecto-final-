from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

tf = None


def _get_tf():
    global tf
    if tf is None:
        try:
            import tensorflow as _tf

            tf = _tf
        except Exception as e:  # pragma: no cover
            raise RuntimeError("TensorFlow is required for the transformer model") from e
    return tf


@dataclass
class TransformerConfig:
    d_model: int = 32
    num_heads: int = 4
    ff_dim: int = 64
    dropout: float = 0.1
    num_blocks: int = 1
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 20
    random_state: int = 42


def _require_tf():
    return _get_tf()


def _transformer_block(inputs, d_model: int, num_heads: int, ff_dim: int, dropout: float):
    tf = _require_tf()
    attn = tf.keras.layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, d_model // num_heads),
        dropout=dropout,
    )
    x = attn(inputs, inputs)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(inputs + x)
    ff = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(d_model),
        ]
    )
    x2 = ff(x)
    x2 = tf.keras.layers.Dropout(dropout)(x2)
    return tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + x2)


def build_tabular_transformer(n_features: int, config: TransformerConfig | None = None):
    tf = _require_tf()
    cfg = config or TransformerConfig()
    inputs = tf.keras.Input(shape=(n_features,), name="features")
    # Project each scalar feature into a token embedding: (batch, n_features, d_model)
    x = tf.keras.layers.Reshape((n_features, 1))(inputs)
    x = tf.keras.layers.Dense(cfg.d_model)(x)
    # Learnable positional embedding
    positions = tf.range(start=0, limit=n_features, delta=1)
    pos_embed = tf.keras.layers.Embedding(input_dim=n_features, output_dim=cfg.d_model)(positions)
    x = x + pos_embed
    for _ in range(max(1, cfg.num_blocks)):
        x = _transformer_block(x, cfg.d_model, cfg.num_heads, cfg.ff_dim, cfg.dropout)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(cfg.dropout)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="conversion_prob")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="marketing_tabular_transformer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def train_transformer(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    config: TransformerConfig | None = None,
    verbose: int = 0,
):
    tf = _require_tf()
    cfg = config or TransformerConfig()
    tf.keras.utils.set_random_seed(cfg.random_state)
    model = build_tabular_transformer(X_train.shape[1], cfg)
    monitor = "val_loss" if X_val is not None else "loss"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=3,
            restore_best_weights=True,
        )
    ]
    validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
    history = model.fit(
        X_train,
        y_train,
        validation_data=validation_data,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=verbose,
    )
    return model, history


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    results = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    return {k: float(v) for k, v in results.items()}


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    preds = model.predict(X, verbose=0)
    return np.asarray(preds).reshape(-1)


def save_model_bundle(model, preprocessor, config: TransformerConfig, path: str | Path) -> str:
    import joblib

    bundle_dir = Path(path)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    model_path = bundle_dir / "transformer_model.keras"
    model.save(model_path)
    joblib.dump(preprocessor, bundle_dir / "preprocessor.joblib")
    joblib.dump(asdict(config), bundle_dir / "config.joblib")
    return str(model_path)


def load_model_bundle(path: str | Path):
    import joblib

    tf = _require_tf()
    bundle_dir = Path(path)
    model = tf.keras.models.load_model(bundle_dir / "transformer_model.keras")
    preprocessor = joblib.load(bundle_dir / "preprocessor.joblib")
    config_dict = joblib.load(bundle_dir / "config.joblib")
    config = TransformerConfig(**config_dict)
    return model, preprocessor, config
