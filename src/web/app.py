from __future__ import annotations

import hmac
import os
import secrets
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session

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
from url_audit import audit_url

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
DATA_PATH = BASE_DIR / "digital_marketing_campaign_dataset.csv"
BUNDLE_DIR = BASE_DIR / "artifacts" / "model_bundle"


def build_app(data_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("APP_SECRET_KEY") or secrets.token_hex(32)
    app.config["DATA_PATH"] = str(data_path or DATA_PATH)
    app.config["BUNDLE_DIR"] = str(BUNDLE_DIR)
    app.config["LAST_REPORT"] = None
    app.config["MODEL_METRICS"] = None
    app.config["LAST_AUDIT"] = None
    app.config["APP_USER"] = os.environ.get("APP_USER", "").strip()
    app.config["APP_PASSWORD"] = os.environ.get("APP_PASSWORD", "")

    def _is_logged_in() -> bool:
        return bool(session.get("user"))

    def _auth_required():
        if not _is_logged_in():
            return jsonify({"ok": False, "error": "No autenticado"}), 401
        return None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/api/session")
    def api_session():
        return jsonify({"ok": True, "authenticated": _is_logged_in(), "user": session.get("user")})

    @app.post("/api/login")
    def api_login():
        expected_user = app.config["APP_USER"]
        expected_password = app.config["APP_PASSWORD"]
        if not expected_user or not expected_password:
            return jsonify({
                "ok": False,
                "error": "Autenticación no configurada. Define APP_USER y APP_PASSWORD en el archivo .env.",
            }), 503
        payload = request.get_json(silent=True) or {}
        username = str(payload.get("username", "")).strip()
        password = str(payload.get("password", ""))
        user_ok = hmac.compare_digest(username, expected_user)
        password_ok = hmac.compare_digest(password, expected_password)
        if user_ok and password_ok:
            session["user"] = username
            return jsonify({"ok": True, "user": username})
        return jsonify({"ok": False, "error": "Credenciales inválidas"}), 401

    @app.post("/api/logout")
    def api_logout():
        session.pop("user", None)
        return jsonify({"ok": True})

    @app.post("/api/load")
    def api_load():
        auth = _auth_required()
        if auth:
            return auth
        try:
            if "file" in request.files and request.files["file"].filename:
                file = request.files["file"]
                df = pd.read_csv(file)
            else:
                payload = request.get_json(silent=True) or {}
                source = payload.get("path", app.config["DATA_PATH"])
                df = load_marketing_data(source)
            issues = validate_marketing_data(df)
            summary = get_dataset_summary(df)
            summary["issues"] = issues
            summary["preview"] = df.head(10).fillna("").to_dict(orient="records")
            return jsonify({"ok": True, "summary": summary})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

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
                source = payload.get("path", app.config["DATA_PATH"])
                df = load_marketing_data(source)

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
            app.config["MODEL_METRICS"] = metrics
            return jsonify(
                {
                    "ok": True,
                    "metrics": metrics,
                    "features": len(prepared.feature_names),
                }
            )
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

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
                    source = payload.get("path", app.config["DATA_PATH"])
                    df = load_marketing_data(source)
            cleaned = clean_marketing_data(df)
            report = compute_marketing_report(cleaned)
            recs = recommend_content(report, cleaned)
            app.config["LAST_REPORT"] = {"report": report, "recommendations": recs}
            texts = generate_campaign_texts(report, app.config.get("LAST_AUDIT"))
            return jsonify({"ok": True, "report": report, "recommendations": recs, "campaign_texts": texts})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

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
            app.config["LAST_AUDIT"] = audit
            audit_recs = recommend_from_audit(audit)
            texts = generate_campaign_texts(app.config.get("LAST_REPORT", {}).get("report") if app.config.get("LAST_REPORT") else None, audit)
            # migrate actionable recs into the shared platform recommendations
            existing = (app.config.get("LAST_REPORT") or {}).get("recommendations") or []
            merged = list(existing)
            seen = { (r.get("title"), r.get("action")) for r in merged }
            for r in audit_recs:
                key = (r.get("title"), r.get("action"))
                if key not in seen:
                    merged.append(r)
                    seen.add(key)
            return jsonify({"ok": True, "audit": audit, "recommendations": merged[:10], "campaign_texts": texts})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    @app.post("/api/campaign-texts")
    def api_campaign_texts():
        auth = _auth_required()
        if auth:
            return auth
        report = (app.config.get("LAST_REPORT") or {}).get("report")
        audit = app.config.get("LAST_AUDIT")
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
                return jsonify({"ok": False, "error": "No records provided"}), 400
            model, preprocessor, _ = load_model_bundle(app.config["BUNDLE_DIR"])
            df = pd.DataFrame(records)
            if DEFAULT_TARGET in df.columns:
                df = df.drop(columns=[DEFAULT_TARGET])
            X_proc = transform_new_data(preprocessor, df)
            probs = predict_proba(model, X_proc)
            return jsonify({"ok": True, "probabilities": [round(float(p), 6) for p in probs]})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)}), 400

    return app


app = build_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
