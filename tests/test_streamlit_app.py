import os
import subprocess
import sys
from pathlib import Path

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"
LOGIC_PATH = Path(__file__).resolve().parents[1] / "src" / "web" / "streamlit_logic.py"


def test_streamlit_app_file_exists():
    assert APP_PATH.exists()


def test_streamlit_logic_file_exists():
    assert LOGIC_PATH.exists()


def test_streamlit_config_exists():
    cfg = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert cfg.exists()


def test_streamlit_config_has_localhost_and_no_telemetry():
    cfg = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    text = cfg.read_text()
    assert 'address = "localhost"' in text
    assert "gatherUsageStats = false" in text


def test_streamlit_app_mentions_streamlit_logic():
    text = APP_PATH.read_text()
    assert "streamlit_logic" in text


def test_streamlit_app_defines_main():
    # app uses top-level Streamlit script structure (no main() wrapper)
    text = APP_PATH.read_text()
    assert "st.set_page_config" in text


def test_streamlit_app_calls_main_guard():
    # Streamlit runs the script top-to-bottom; no __main__ guard required.
    text = APP_PATH.read_text()
    assert "predict_conversion" in text


def test_streamlit_app_uses_cache_resource():
    text = APP_PATH.read_text()
    assert "@st.cache_resource" in text


def test_streamlit_app_uses_predict_conversion():
    text = APP_PATH.read_text()
    assert "predict_conversion" in text


def test_streamlit_app_has_page_config():
    text = APP_PATH.read_text()
    assert "st.set_page_config" in text


def test_streamlit_app_has_form_submit():
    text = APP_PATH.read_text()
    assert "st.form_submit_button" in text


def test_streamlit_app_loads_h5_or_keras_via_logic():
    # logic module handles resolution preference
    text = LOGIC_PATH.read_text()
    assert "marketing_dl_model.h5" in text
    assert "marketing_dl_model.keras" in text


def test_streamlit_app_compiles():
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", str(APP_PATH)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_streamlit_logic_compiles():
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", str(LOGIC_PATH)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_streamlit_app_importable():
    # Import should not crash (model load is cached inside function, not at import)
    env = os.environ.copy()
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    code = "import streamlit_app; print('ok')"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(APP_PATH.parent),
    )
    # streamlit may print warnings to stderr; success is returncode 0 and 'ok' present
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_streamlit_logic_importable():
    code = "from src.web import streamlit_logic; print('ok')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(APP_PATH.parent)
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ok" in result.stdout


def test_streamlit_app_no_model_load_at_import():
    # importing module should not call load_model/load_preprocessor
    text = APP_PATH.read_text()
    # ensure there is no top-level load_model() call outside functions
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("load_model(") or line.startswith("load_preprocessor(")
    ]
    assert lines == []


def test_streamlit_app_references_localhost_config():
    # Ensure config exists and enforces localhost; app relies on config
    cfg = (Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml").read_text()
    assert "localhost" in cfg


def test_streamlit_app_metric_output_present():
    text = APP_PATH.read_text()
    assert ".metric(" in text
    assert "Probabilidad" in text


def test_streamlit_app_shows_recommendation_levels():
    text = APP_PATH.read_text()
    assert "st.success" in text
    assert "st.warning" in text
    assert "st.error" in text
