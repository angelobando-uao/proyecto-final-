import numpy as np
import pytest
from src.model.transformer_model import (
    TransformerConfig,
    build_tabular_transformer,
    evaluate_model,
    load_model_bundle,
    predict_proba,
    save_model_bundle,
    train_transformer,
)
from src.preprocessing.cleaner import prepare_data


@pytest.fixture(scope="module")
def prepared_data(sample_df):
    df = sample_df.sample(120, random_state=42).reset_index(drop=True)
    return prepare_data(df, test_size=0.2, random_state=42)


@pytest.fixture(scope="module")
def small_config():
    return TransformerConfig(
        d_model=8, num_heads=2, ff_dim=16, dropout=0.1, num_blocks=1, epochs=1, batch_size=32
    )


@pytest.fixture(scope="module")
def trained_model(prepared_data, small_config):
    model, history = train_transformer(
        prepared_data.X_train_proc,
        prepared_data.y_train,
        prepared_data.X_test_proc,
        prepared_data.y_test,
        config=small_config,
        verbose=0,
    )
    return model, history


def test_config_defaults():
    cfg = TransformerConfig()
    assert cfg.d_model == 32
    assert cfg.num_heads == 4
    assert cfg.epochs == 20


def test_config_custom():
    cfg = TransformerConfig(d_model=16, epochs=5)
    assert cfg.d_model == 16
    assert cfg.epochs == 5


def test_build_model_returns_model(prepared_data, small_config):
    model = build_tabular_transformer(prepared_data.X_train_proc.shape[1], small_config)
    assert model is not None


def test_build_model_output_shape(prepared_data, small_config):
    model = build_tabular_transformer(prepared_data.X_train_proc.shape[1], small_config)
    out = model.predict(prepared_data.X_test_proc[:4], verbose=0)
    assert out.shape == (4, 1)


def test_build_model_compiled(prepared_data, small_config):
    model = build_tabular_transformer(prepared_data.X_train_proc.shape[1], small_config)
    assert model.loss == "binary_crossentropy"


def test_build_model_name(prepared_data, small_config):
    model = build_tabular_transformer(prepared_data.X_train_proc.shape[1], small_config)
    assert model.name == "marketing_tabular_transformer"


def test_train_returns_model_and_history(trained_model):
    model, history = trained_model
    assert model is not None
    assert hasattr(history, "history")


def test_train_history_has_loss(trained_model):
    _, history = trained_model
    assert "loss" in history.history


def test_train_history_has_val_loss(trained_model):
    _, history = trained_model
    assert "val_loss" in history.history


def test_train_respects_epochs(prepared_data):
    cfg = TransformerConfig(d_model=8, num_heads=2, ff_dim=8, epochs=1, batch_size=16)
    _model, history = train_transformer(
        prepared_data.X_train_proc, prepared_data.y_train, config=cfg, verbose=0
    )
    assert len(history.history["loss"]) >= 1


def test_evaluate_returns_dict(trained_model, prepared_data):
    model, _ = trained_model
    metrics = evaluate_model(model, prepared_data.X_test_proc, prepared_data.y_test)
    assert isinstance(metrics, dict)


def test_evaluate_has_loss(trained_model, prepared_data):
    model, _ = trained_model
    metrics = evaluate_model(model, prepared_data.X_test_proc, prepared_data.y_test)
    assert "loss" in metrics


def test_evaluate_has_accuracy(trained_model, prepared_data):
    model, _ = trained_model
    metrics = evaluate_model(model, prepared_data.X_test_proc, prepared_data.y_test)
    assert "accuracy" in metrics


def test_evaluate_has_auc(trained_model, prepared_data):
    model, _ = trained_model
    metrics = evaluate_model(model, prepared_data.X_test_proc, prepared_data.y_test)
    assert "auc" in metrics


def test_evaluate_values_are_floats(trained_model, prepared_data):
    model, _ = trained_model
    metrics = evaluate_model(model, prepared_data.X_test_proc, prepared_data.y_test)
    assert all(isinstance(v, float) for v in metrics.values())


def test_predict_proba_shape(trained_model, prepared_data):
    model, _ = trained_model
    probs = predict_proba(model, prepared_data.X_test_proc[:10])
    assert probs.shape == (10,)


def test_predict_proba_range(trained_model, prepared_data):
    model, _ = trained_model
    probs = predict_proba(model, prepared_data.X_test_proc)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)


def test_predict_proba_single_row(trained_model, prepared_data):
    model, _ = trained_model
    probs = predict_proba(model, prepared_data.X_test_proc[:1])
    assert len(probs) == 1


def test_save_and_load_bundle(trained_model, prepared_data, small_config, tmp_path):
    model, _ = trained_model
    bundle_dir = tmp_path / "bundle"
    save_model_bundle(model, prepared_data.preprocessor, small_config, str(bundle_dir))
    loaded_model, loaded_pre, loaded_cfg = load_model_bundle(str(bundle_dir))
    assert loaded_model is not None
    assert loaded_pre is not None
    assert isinstance(loaded_cfg, TransformerConfig)


def test_loaded_bundle_predicts(trained_model, prepared_data, small_config, tmp_path):
    model, _ = trained_model
    bundle_dir = tmp_path / "bundle2"
    save_model_bundle(model, prepared_data.preprocessor, small_config, str(bundle_dir))
    loaded_model, loaded_pre, _loaded_cfg = load_model_bundle(str(bundle_dir))
    Xt = loaded_pre.transform(prepared_data.X_test.head(5))
    probs = predict_proba(loaded_model, Xt)
    assert len(probs) == 5


def test_loaded_config_matches(trained_model, prepared_data, small_config, tmp_path):
    model, _ = trained_model
    bundle_dir = tmp_path / "bundle3"
    save_model_bundle(model, prepared_data.preprocessor, small_config, str(bundle_dir))
    _, _, loaded_cfg = load_model_bundle(str(bundle_dir))
    assert loaded_cfg.d_model == small_config.d_model
    assert loaded_cfg.epochs == small_config.epochs


def test_model_with_different_block_count(prepared_data):
    cfg = TransformerConfig(d_model=8, num_heads=2, ff_dim=8, num_blocks=2, epochs=1, batch_size=16)
    model = build_tabular_transformer(prepared_data.X_train_proc.shape[1], cfg)
    out = model.predict(prepared_data.X_test_proc[:2], verbose=0)
    assert out.shape == (2, 1)
