from __future__ import annotations

import hmac
import logging
import os
import secrets
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session

from src.config.network import get_bind_host
from src.data.loader import get_dataset_summary, load_marketing_data, validate_marketing_data
from src.model.transformer_model import (
    TransformerConfig,
    evaluate_model,
    load_model_bundle,
    predict_proba,
    save_model_bundle,
    train_transformer,
)
from src.preprocessing.cleaner import (
    DEFAULT_TARGET,
    clean_marketing_data,
    prepare_data,
    transform_new_data,
)
from src.services.marketing import (
    compute_marketing_report,
    generate_campaign_texts,
    recommend_content,
    recommend_from_audit,
)
from src.services.rate_limit import AttemptLimiter
from src.services.session_state import SessionStateStore
from url_audit import audit_url

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
DATA_PATH = BASE_DIR / "digital_marketing_campaign_dataset.csv"
BUNDLE_DIR = BASE_DIR / "artifacts" / "model_bundle"

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _positive_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def _load_secret_key() -> str:
    key = (os.environ.get("APP_SECRET_KEY") or "").strip()
    if key:
        return key
    environment = (os.environ.get("APP_ENV") or "development").strip().lower()
    if environment == "production":
        raise RuntimeError(
            "APP_SECRET_KEY es obligatoria cuando APP_ENV=production. "
            "Defínela en el archivo .env antes de arrancar."
        )
    logger.warning(
        "APP_SECRET_KEY no está definida; se genera una clave aleatoria solo para desarrollo."
    )
    return secrets.token_hex(32)


def build_app(data_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.secret_key = _load_secret_key()
    app.config.update(
        DATA_PATH=str(data_path or DATA_PATH),
        BUNDLE_DIR=str(BUNDLE_DIR),
        APP_USER=os.environ.get("APP_USER", "").strip(),
        APP_PASSWORD=os.environ.get("APP_PASSWORD", ""),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=_env_bool("SESSION_COOKIE_SECURE", False),
    )

    limiter = AttemptLimiter(
        max_attempts=_positive_int("LOGIN_MAX_ATTEMPTS", 5),
        window_seconds=float(_positive_int("LOGIN_WINDOW_SECONDS", 900)),
    )
    store = SessionStateStore()
    app.extensions["login_limiter"] = limiter
    app.extensions["session_state"] = store
    allowed_data_path = Path(app.config["DATA_PATH"]).expanduser().resolve()

    def _is_logged_in() -> bool:
        return bool(session.get("user"))

    def _auth_required():
        if not _is_logged_in():
            return jsonify({"ok": False, "error": "No autenticado"}), 401
        return None

    def _sid() -> str:
        sid = session.get("sid")
        if not sid:
            sid = secrets.token_urlsafe(24)
            session["sid"] = sid
        return sid

    def _state() -> dict:
        return store.get(_sid())

    def _client_ip() -> str:
        return request.remote_addr or "desconocida"

    def _login_keys(username: str) -> tuple[str, str]:
        ip = _client_ip()
        return limiter.build_key(ip), limiter.build_key(ip, username)

    def _dataset_source(payload: dict) -> Path:
        requested = payload.get("path")
        if requested in (None, ""):
            return allowed_data_path
        try:
            candidate = Path(str(requested)).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError("La ruta del dataset no es válida.") from exc
        if candidate != allowed_data_path:
            raise ValueError("Solo se permite cargar el dataset configurado.")
        return candidate

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/session")
    def api_session():
        return jsonify(
            {"ok": True, "authenticated": _is_logged_in(), "user": session.get("user")}
        )

    @app.post("/api/login")
    def api_login():
        expected_user = app.config["APP_USER"]
        expected_password = app.config["APP_PASSWORD"]
        if not expected_user or not expected_password:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": (
                            "Autenticación no configurada. Define APP_USER y APP_PASSWORD "
                            "en el archivo .env."
                        ),
                    }
                ),
                503,
            )

        payload = request.get_json(silent=True) or {}
        username = str(payload.get("username", "")).strip()
        password = str(payload.get("password", ""))
        keys = _login_keys(username)

        if any(limiter.is_limited(key) for key in keys):
            retry_after = max(limiter.retry_after(key) for key in keys)
            response = jsonify(
                {
                    "ok": False,
                    "error": "Demasiados intentos fallidos. Intenta de nuevo más tarde.",
                }
            )
            response.status_code = 429
            response.headers["Retry-After"] = str(retry_after)
            return response

        user_ok = hmac.compare_digest(username, expected_user)
        password_ok = hmac.compare_digest(password, expected_password)
        if user_ok and password_ok:
            for key in keys:
                limiter.reset(key)
            session.clear()
            session["user"] = username
            session["sid"] = secrets.token_urlsafe(24)
            return jsonify({"ok": True, "user": username})

        for key in keys:
            limiter.register_failure(key)
        return jsonify({"ok": False, "error": "Credenciales inválidas"}), 401

    @app.post("/api/logout")
    def api_logout():
        store.clear(str(session.get("sid") or ""))
        session.clear()
        return jsonify({"ok": True})

    @app.post("/api/load")
    def api_load():
        auth = _auth_required()
        if auth:
            return auth
        try:
            if "file" in request.files and request.files["file"].filename:
                df = pd.read_csv(request.files["file"])
            else:
                payload = request.get_json(silent=True) or {}
                df = load_marketing_data(_dataset_source(payload))
            issues = validate_marketing_data(df)
            summary = get_dataset_summary(df)
            summary["issues"] = issues
            summary["preview"] = df.head(10).fillna("").to_dict(orient="records")
            return jsonify({"ok": True, "summary": summary})
        except ValueError as exc:
            app.logger.warning("Solicitud inválida en /api/load: %s", exc)
            return jsonify({"ok": False, "error": "Solicitud inválida."}), 400
        except Exception:
            app.logger.exception("Error al cargar el dataset")
            return jsonify({"ok": False, "error": "No se pudo cargar el dataset."}), 400

    @app.post("/api/train")
    def api_train():
        auth = _auth_required()
        if auth:
            return auth
        try:
            if "file" in request.files and request.files["file"].filename:
                df = pd.read_csv(request.files["file"])
            else:
                payload = request.get_json(silent=True) or {}
                df = load_marketing_data(_dataset_source(payload))

            config = TransformerConfig(epochs=6, batch_size=32, d_model=16, num_heads=4, ff_dim=32)
            prepared = prepare_data(df, target=DEFAULT_TARGET)
            model, _ = train_transformer(
                prepared.X_train_proc,
                prepared.y_train,
                prepared.X_test_proc,
                prepared.y_test,
                config=config,
                verbose=0,
            )
            metrics = evaluate_model(model, prepared.X_test_proc, prepared.y_test)
            save_model_bundle(model, prepared.preprocessor, config, app.config["BUNDLE_DIR"])
            store.set(_sid(), "model_metrics", metrics)
            return jsonify(
                {
                    "ok": True,
                    "metrics": metrics,
                    "features": len(prepared.feature_names),
                }
            )
        except ValueError as exc:
            app.logger.warning("Solicitud inválida en /api/train: %s", exc)
            return jsonify({"ok": False, "error": "Solicitud inválida."}), 400
        except Exception:
            app.logger.exception("Error durante el entrenamiento")
            return jsonify({"ok": False, "error": "No se pudo entrenar el modelo."}), 400

    @app.post("/api/report")
    def api_report():
        auth = _auth_required()
        if auth:
            return auth
        try:
            if "file" in request.files and request.files["file"].filename:
                df = pd.read_csv(request.files["file"])
            else:
                payload = request.get_json(silent=True) or {}
                if "records" in payload:
                    df = pd.DataFrame(payload["records"])
                else:
                    df = load_marketing_data(_dataset_source(payload))
            cleaned = clean_marketing_data(df)
            report = compute_marketing_report(cleaned)
            recs = recommend_content(report, cleaned)
            store.set(_sid(), "last_report", {"report": report, "recommendations": recs})
            texts = generate_campaign_texts(report, _state().get("last_audit"))
            return jsonify(
                {
                    "ok": True,
                    "report": report,
                    "recommendations": recs,
                    "campaign_texts": texts,
                }
            )
        except ValueError as exc:
            app.logger.warning("Solicitud inválida en /api/report: %s", exc)
            return jsonify({"ok": False, "error": "Solicitud inválida."}), 400
        except Exception:
            app.logger.exception("Error al generar el reporte")
            return jsonify({"ok": False, "error": "No se pudo generar el reporte."}), 400

    @app.post("/api/audit-url")
    def api_audit_url():
        auth = _auth_required()
        if auth:
            return auth
        try:
            payload = request.get_json(silent=True) or {}
            url = str(payload.get("url", "")).strip()
            audit = audit_url(url)
            if not audit.get("ok"):
                return jsonify(audit), 400
            store.set(_sid(), "last_audit", audit)
            state = _state()
            audit_recs = recommend_from_audit(audit)
            report_state = state.get("last_report") or {}
            texts = generate_campaign_texts(report_state.get("report"), audit)
            existing = report_state.get("recommendations") or []
            merged = list(existing)
            seen = {(r.get("title"), r.get("action")) for r in merged}
            for rec in audit_recs:
                key = (rec.get("title"), rec.get("action"))
                if key not in seen:
                    merged.append(rec)
                    seen.add(key)
            return jsonify(
                {
                    "ok": True,
                    "audit": audit,
                    "recommendations": merged[:10],
                    "campaign_texts": texts,
                }
            )
        except Exception:
            app.logger.exception("Error al auditar la URL")
            return jsonify({"ok": False, "error": "No se pudo auditar la URL."}), 400

    @app.post("/api/campaign-texts")
    def api_campaign_texts():
        auth = _auth_required()
        if auth:
            return auth
        state = _state()
        report = (state.get("last_report") or {}).get("report")
        audit = state.get("last_audit")
        return jsonify({"ok": True, "campaign_texts": generate_campaign_texts(report, audit)})

    @app.post("/api/predict")
    def api_predict():
        auth = _auth_required()
        if auth:
            return auth
        try:
            payload = request.get_json(silent=True) or {}
            records = payload.get("records")
            if not records:
                return jsonify({"ok": False, "error": "No se enviaron registros."}), 400
            model, preprocessor, _ = load_model_bundle(app.config["BUNDLE_DIR"])
            df = pd.DataFrame(records)
            if DEFAULT_TARGET in df.columns:
                df = df.drop(columns=[DEFAULT_TARGET])
            X_proc = transform_new_data(preprocessor, df)
            probs = predict_proba(model, X_proc)
            return jsonify({"ok": True, "probabilities": [round(float(p), 6) for p in probs]})
        except Exception:
            app.logger.exception("Error al predecir")
            return jsonify({"ok": False, "error": "No se pudo generar la predicción."}), 400

    return app


app = build_app()

if __name__ == "__main__":
    host = get_bind_host("APP_HOST")
    port = int(os.environ.get("APP_PORT", os.environ.get("PORT", "5000")))
    app.run(host=host, port=port, debug=False)
