import io

import pytest
from src.web.app import (
    build_app,
    compute_marketing_report,
    generate_campaign_texts,
    recommend_content,
    recommend_from_audit,
)


@pytest.fixture()
def app_instance(tmp_path, sample_df):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)
    app = build_app(data_path=csv_path)
    app.config["TESTING"] = True
    app.config["BUNDLE_DIR"] = str(tmp_path / "bundle")
    app.config["APP_USER"] = "admin"
    app.config["APP_PASSWORD"] = "marketing123"
    return app


@pytest.fixture()
def client(app_instance):
    with app_instance.test_client() as c:
        yield c


@pytest.fixture()
def auth_client(app_instance):
    with app_instance.test_client() as c:
        res = c.post("/api/login", json={"username": "admin", "password": "marketing123"})
        assert res.get_json()["ok"] is True
        yield c


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_index_returns_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Marketing" in res.data


def test_session_initially_unauthenticated(client):
    data = client.get("/api/session").get_json()
    assert data["ok"] is True
    assert data["authenticated"] is False


def test_login_success(client):
    res = client.post("/api/login", json={"username": "admin", "password": "marketing123"})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert data["user"] == "admin"


def test_login_failure(client):
    res = client.post("/api/login", json={"username": "admin", "password": "wrong"})
    assert res.status_code == 401
    assert res.get_json()["ok"] is False


def test_logout(client):
    client.post("/api/login", json={"username": "admin", "password": "marketing123"})
    res = client.post("/api/logout")
    assert res.get_json()["ok"] is True
    data = client.get("/api/session").get_json()
    assert data["authenticated"] is False


def test_protected_load_requires_auth(client):
    res = client.post("/api/load", json={})
    assert res.status_code == 401


def test_load_default_path(auth_client):
    res = auth_client.post("/api/load", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "summary" in data


def test_load_summary_has_rows(auth_client):
    res = auth_client.post("/api/load", json={})
    data = res.get_json()
    assert data["summary"]["rows"] > 0


def test_load_summary_has_columns(auth_client):
    res = auth_client.post("/api/load", json={})
    data = res.get_json()
    assert data["summary"]["columns"] > 0


def test_load_summary_has_preview(auth_client):
    res = auth_client.post("/api/load", json={})
    data = res.get_json()
    assert isinstance(data["summary"]["preview"], list)


def test_load_with_file_upload(auth_client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = auth_client.post(
        "/api/load",
        data={"file": (buf, "upload.csv")},
        content_type="multipart/form-data",
    )
    data = res.get_json()
    assert data["ok"] is True


def test_load_missing_path_returns_error(auth_client):
    res = auth_client.post("/api/load", json={"path": "C:/nope/missing.csv"})
    data = res.get_json()
    assert res.status_code == 400
    assert data["ok"] is False


def test_report_default_path(auth_client):
    res = auth_client.post("/api/report", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "report" in data


def test_report_contains_totals(auth_client):
    res = auth_client.post("/api/report", json={})
    report = res.get_json()["report"]
    assert "total_records" in report
    assert "conversion_rate" in report


def test_report_contains_recommendations(auth_client):
    res = auth_client.post("/api/report", json={})
    data = res.get_json()
    assert isinstance(data["recommendations"], list)
    assert len(data["recommendations"]) >= 1


def test_report_with_uploaded_file(auth_client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = auth_client.post(
        "/api/report",
        data={"file": (buf, "upload.csv")},
        content_type="multipart/form-data",
    )
    assert res.get_json()["ok"] is True


def test_report_with_records(auth_client, sample_df):
    records = sample_df.head(20).to_dict(orient="records")
    res = auth_client.post("/api/report", json={"records": records})
    assert res.get_json()["ok"] is True


def test_report_invalid_path(auth_client):
    res = auth_client.post("/api/report", json={"path": "Z:/missing.csv"})
    assert res.status_code == 400


def test_predict_without_records_returns_400(auth_client):
    res = auth_client.post("/api/predict", json={})
    assert res.status_code == 400


def test_train_endpoint(auth_client):
    res = auth_client.post("/api/train", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "metrics" in data
    assert "accuracy" in data["metrics"]


def test_train_then_predict_flow(auth_client, sample_df):
    train_res = auth_client.post("/api/train", json={})
    assert train_res.get_json()["ok"] is True
    records = sample_df.drop(columns=["Conversion"]).head(3).to_dict(orient="records")
    res = auth_client.post("/api/predict", json={"records": records})
    data = res.get_json()
    assert data["ok"] is True
    assert len(data["probabilities"]) == 3
    assert all(0 <= p <= 1 for p in data["probabilities"])


def test_train_with_uploaded_file(auth_client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = auth_client.post(
        "/api/train",
        data={"file": (buf, "u.csv")},
        content_type="multipart/form-data",
    )
    assert res.get_json()["ok"] is True


def test_predict_missing_model_returns_error(tmp_path, sample_df):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)
    app = build_app(data_path=csv_path)
    app.config["TESTING"] = True
    app.config["BUNDLE_DIR"] = str(tmp_path / "no_bundle")
    app.config["APP_USER"] = "admin"
    app.config["APP_PASSWORD"] = "marketing123"
    with app.test_client() as c:
        c.post("/api/login", json={"username": "admin", "password": "marketing123"})
        records = sample_df.drop(columns=["Conversion"]).head(1).to_dict(orient="records")
        res = c.post("/api/predict", json={"records": records})
        assert res.status_code == 400


def test_compute_marketing_report_basic(sample_df):
    report = compute_marketing_report(sample_df)
    assert report["total_records"] == len(sample_df)


def test_compute_marketing_report_has_conversion_rate(sample_df):
    report = compute_marketing_report(sample_df)
    assert 0 <= report["conversion_rate"] <= 100


def test_compute_marketing_report_channel_perf(sample_df):
    report = compute_marketing_report(sample_df)
    assert "channel_performance" in report
    assert len(report["channel_performance"]) > 0


def test_compute_marketing_report_campaign_type_perf(sample_df):
    report = compute_marketing_report(sample_df)
    assert "campaign_type_performance" in report


def test_recommend_content_returns_list(sample_df):
    report = compute_marketing_report(sample_df)
    recs = recommend_content(report, sample_df)
    assert isinstance(recs, list)
    assert len(recs) >= 1


def test_recommend_content_items_have_keys(sample_df):
    report = compute_marketing_report(sample_df)
    recs = recommend_content(report, sample_df)
    for r in recs:
        assert "title" in r
        assert "action" in r
        assert "priority" in r


def test_recommend_content_max_six(sample_df):
    report = compute_marketing_report(sample_df)
    recs = recommend_content(report, sample_df)
    assert len(recs) <= 6


def test_recommend_content_low_ctr(sample_df):
    df = sample_df.copy()
    df["ClickThroughRate"] = 0.01
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert any("CTR" in r["title"] or "CTR" in r["action"] or "CTR" in r["rationale"] for r in recs)


def test_recommend_content_high_time_on_site(sample_df):
    df = sample_df.copy()
    df["TimeOnSite"] = 10
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert not any("landing" in r["title"].lower() for r in recs)


def test_recommend_content_low_time_on_site(sample_df):
    df = sample_df.copy()
    df["TimeOnSite"] = 1.0
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert any("landing" in r["title"].lower() for r in recs)


def test_report_no_conversion_column(minimal_df):
    df = minimal_df.drop(columns=["Conversion"])
    report = compute_marketing_report(df)
    assert report["conversions"] == 0


def test_load_returns_issues_key(auth_client):
    data = auth_client.post("/api/load", json={}).get_json()
    assert "issues" in data["summary"]


def test_recommend_content_handles_no_channels(minimal_df):
    df = minimal_df.drop(columns=["CampaignChannel"])
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert isinstance(recs, list)


def test_compute_report_avg_ctr(minimal_df):
    report = compute_marketing_report(minimal_df)
    assert "avg_ctr" in report


def test_audit_url_requires_auth(client):
    res = client.post("/api/audit-url", json={"url": "https://example.com"})
    assert res.status_code == 401


def test_campaign_texts_requires_auth(client):
    res = client.post("/api/campaign-texts")
    assert res.status_code == 401


def test_audit_url_validation(auth_client):
    res = auth_client.post("/api/audit-url", json={"url": ""})
    data = res.get_json()
    assert res.status_code == 400
    assert data["ok"] is False


def test_audit_url_success_mocked(auth_client, monkeypatch):
    fake = {
        "ok": True,
        "url": "https://example.com",
        "platform": "example.com",
        "score": 72.5,
        "grade": "Bueno",
        "categories": [{"name": "SEO y metadatos", "score": 70, "weight": 0.2}],
        "signals": {
            "ctas": 2,
            "forms": 1,
            "tracking": ["Google Analytics / GTM"],
            "social": ["Instagram"],
            "https": True,
            "latency_s": 1.2,
        },
        "recommendations": [
            {
                "priority": "Alta",
                "title": "Mejorar CTA",
                "action": "Agregar CTA visible",
                "why": "Faltan acciones claras",
            }
        ],
        "notes": [],
    }
    monkeypatch.setattr("src.web.app.audit_url", lambda url: fake)
    res = auth_client.post("/api/audit-url", json={"url": "https://example.com"})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert data["audit"]["score"] == 72.5
    assert isinstance(data["campaign_texts"], list)
    assert len(data["campaign_texts"]) >= 1
    assert any(r["title"] == "Mejorar CTA" for r in data["recommendations"])


def test_campaign_texts_endpoint(auth_client):
    res = auth_client.post("/api/campaign-texts")
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert isinstance(data["campaign_texts"], list)


def test_recommend_from_audit_maps_fields():
    audit = {
        "ok": True,
        "recommendations": [{"priority": "Alta", "title": "T", "action": "A", "why": "W"}],
    }
    recs = recommend_from_audit(audit)
    assert recs[0]["rationale"] == "W"
    assert recs[0]["source"] == "diagnostico_url"


def test_generate_campaign_texts_returns_items():
    texts = generate_campaign_texts(
        {
            "conversion_rate": 5,
            "channel_performance": [{"channel": "Email", "conversion_rate": 12}],
        },
        {"ok": True, "platform": "miweb.com", "signals": {"tracking": [], "ctas": 0}},
    )
    assert len(texts) >= 3
    assert all("headline" in t and "copy" in t and "cta" in t for t in texts)


@pytest.mark.parametrize("endpoint", ["/api/load", "/api/train", "/api/report"])
def test_rutas_arbitrarias_rechazadas(auth_client, endpoint):
    res = auth_client.post(endpoint, json={"path": "C:/Windows/win.ini"})
    assert res.status_code == 400
    assert res.get_json()["ok"] is False


def test_error_interno_no_se_expone(auth_client, monkeypatch):
    def boom(_path):
        raise RuntimeError("detalle interno sensible")

    monkeypatch.setattr("src.web.app.load_marketing_data", boom)
    res = auth_client.post("/api/load", json={})
    body = res.get_data(as_text=True)
    assert res.status_code == 400
    assert "detalle interno" not in body


def test_sesiones_no_comparten_auditoria(app_instance, monkeypatch):
    fake_audit = {
        "ok": True,
        "url": "https://example.com",
        "platform": "example.com",
        "score": 60,
        "grade": "Bueno",
        "categories": [],
        "signals": {"ctas": 0, "tracking": [], "social": [], "https": True},
        "recommendations": [],
        "notes": [],
    }
    monkeypatch.setattr("src.web.app.audit_url", lambda _url: fake_audit)
    client_a = app_instance.test_client()
    client_b = app_instance.test_client()
    for client in (client_a, client_b):
        res = client.post("/api/login", json={"username": "admin", "password": "marketing123"})
        assert res.get_json()["ok"] is True

    assert client_a.post("/api/audit-url", json={"url": "https://example.com"}).status_code == 200
    texts_a = client_a.post("/api/campaign-texts").get_json()["campaign_texts"]
    texts_b = client_b.post("/api/campaign-texts").get_json()["campaign_texts"]

    assert any(t["objective"] == "Captura de leads" for t in texts_a)
    assert not any(t["objective"] == "Captura de leads" for t in texts_b)


def test_login_bloquea_tras_cinco_intentos(client):
    for _ in range(5):
        res = client.post(
            "/api/login",
            json={"username": "admin", "password": "incorrecta"},
            environ_base={"REMOTE_ADDR": "10.10.10.10"},
        )
        assert res.status_code == 401

    res = client.post(
        "/api/login",
        json={"username": "admin", "password": "incorrecta"},
        environ_base={"REMOTE_ADDR": "10.10.10.10"},
    )
    assert res.status_code == 429
    assert "Retry-After" in res.headers


def test_login_bloqueo_es_por_ip(client):
    for _ in range(5):
        client.post(
            "/api/login",
            json={"username": "admin", "password": "incorrecta"},
            environ_base={"REMOTE_ADDR": "10.10.10.11"},
        )

    otro_ip = client.post(
        "/api/login",
        json={"username": "admin", "password": "incorrecta"},
        environ_base={"REMOTE_ADDR": "10.10.10.12"},
    )
    assert otro_ip.status_code == 401

    mismo_ip = client.post(
        "/api/login",
        json={"username": "otro", "password": "incorrecta"},
        environ_base={"REMOTE_ADDR": "10.10.10.11"},
    )
    assert mismo_ip.status_code == 429


def test_login_exitoso_reinicia_contador(client):
    for _ in range(4):
        client.post(
            "/api/login",
            json={"username": "admin", "password": "incorrecta"},
            environ_base={"REMOTE_ADDR": "10.10.10.13"},
        )
    ok = client.post(
        "/api/login",
        json={"username": "admin", "password": "marketing123"},
        environ_base={"REMOTE_ADDR": "10.10.10.13"},
    )
    assert ok.status_code == 200

    despues = client.post(
        "/api/login",
        json={"username": "admin", "password": "incorrecta"},
        environ_base={"REMOTE_ADDR": "10.10.10.13"},
    )
    assert despues.status_code == 401


def test_cookie_de_sesion_endurecida(client):
    res = client.post("/api/login", json={"username": "admin", "password": "marketing123"})
    cookie = res.headers.get("Set-Cookie", "")
    assert "HttpOnly" in cookie
    assert "SameSite=Lax" in cookie


def test_cookie_secure_configurable(tmp_path, sample_df, monkeypatch):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "1")
    app = build_app(data_path=csv_path)
    app.config["APP_USER"] = "admin"
    app.config["APP_PASSWORD"] = "marketing123"
    with app.test_client() as client:
        res = client.post("/api/login", json={"username": "admin", "password": "marketing123"})
        assert "Secure" in res.headers.get("Set-Cookie", "")


def test_produccion_exige_app_secret_key(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("APP_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="APP_SECRET_KEY"):
        build_app()
