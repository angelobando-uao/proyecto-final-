import io

import pytest
from src.web.app import build_app, compute_marketing_report, recommend_content


@pytest.fixture()
def app_instance(tmp_path, sample_df):
    csv_path = tmp_path / "data.csv"
    sample_df.to_csv(csv_path, index=False)
    app = build_app(data_path=csv_path)
    app.config["TESTING"] = True
    app.config["BUNDLE_DIR"] = str(tmp_path / "bundle")
    return app


@pytest.fixture()
def client(app_instance):
    with app_instance.test_client() as c:
        yield c


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_index_returns_html(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Marketing" in res.data


def test_load_default_path(client):
    res = client.post("/api/load", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "summary" in data


def test_load_summary_has_rows(client):
    res = client.post("/api/load", json={})
    data = res.get_json()
    assert data["summary"]["rows"] > 0


def test_load_summary_has_columns(client):
    res = client.post("/api/load", json={})
    data = res.get_json()
    assert data["summary"]["columns"] > 0


def test_load_summary_has_preview(client):
    res = client.post("/api/load", json={})
    data = res.get_json()
    assert isinstance(data["summary"]["preview"], list)


def test_load_with_file_upload(client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = client.post(
        "/api/load",
        data={"file": (buf, "upload.csv")},
        content_type="multipart/form-data",
    )
    data = res.get_json()
    assert data["ok"] is True


def test_load_missing_path_returns_error(client):
    res = client.post("/api/load", json={"path": "C:/nope/missing.csv"})
    data = res.get_json()
    assert res.status_code == 400
    assert data["ok"] is False


def test_report_default_path(client):
    res = client.post("/api/report", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "report" in data


def test_report_contains_totals(client):
    res = client.post("/api/report", json={})
    report = res.get_json()["report"]
    assert "total_records" in report
    assert "conversion_rate" in report


def test_report_contains_recommendations(client):
    res = client.post("/api/report", json={})
    data = res.get_json()
    assert isinstance(data["recommendations"], list)
    assert len(data["recommendations"]) >= 1


def test_report_with_uploaded_file(client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = client.post(
        "/api/report",
        data={"file": (buf, "upload.csv")},
        content_type="multipart/form-data",
    )
    assert res.get_json()["ok"] is True


def test_report_with_records(client, sample_df):
    records = sample_df.head(20).to_dict(orient="records")
    res = client.post("/api/report", json={"records": records})
    assert res.get_json()["ok"] is True


def test_report_invalid_path(client):
    res = client.post("/api/report", json={"path": "Z:/missing.csv"})
    assert res.status_code == 400


def test_predict_without_records_returns_400(client):
    res = client.post("/api/predict", json={})
    assert res.status_code == 400


def test_train_endpoint(client):
    res = client.post("/api/train", json={})
    data = res.get_json()
    assert res.status_code == 200
    assert data["ok"] is True
    assert "metrics" in data
    assert "accuracy" in data["metrics"]


def test_train_then_predict_flow(client, sample_df):
    train_res = client.post("/api/train", json={})
    assert train_res.get_json()["ok"] is True
    records = sample_df.drop(columns=["Conversion"]).head(3).to_dict(orient="records")
    res = client.post("/api/predict", json={"records": records})
    data = res.get_json()
    assert data["ok"] is True
    assert len(data["probabilities"]) == 3
    assert all(0 <= p <= 1 for p in data["probabilities"])


def test_train_with_uploaded_file(client, sample_df):
    buf = io.BytesIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    res = client.post(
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
    with app.test_client() as c:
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


def test_load_returns_issues_key(client):
    data = client.post("/api/load", json={}).get_json()
    assert "issues" in data["summary"]


def test_recommend_content_handles_no_channels(minimal_df):
    df = minimal_df.drop(columns=["CampaignChannel"])
    report = compute_marketing_report(df)
    recs = recommend_content(report, df)
    assert isinstance(recs, list)


def test_compute_report_avg_ctr(minimal_df):
    report = compute_marketing_report(minimal_df)
    assert "avg_ctr" in report
