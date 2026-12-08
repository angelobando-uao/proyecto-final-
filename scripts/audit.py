from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import (  # noqa: E402
    get_dataset_summary,
    load_marketing_data,
    validate_marketing_data,
)
from src.preprocessing.cleaner import prepare_data  # noqa: E402


def main():
    data_path = ROOT / "digital_marketing_campaign_dataset.csv"
    report = {"project": "Proyecto-final", "status": "ok", "checks": []}

    if not data_path.exists():
        report["status"] = "error"
        report["checks"].append({"name": "dataset_exists", "ok": False, "detail": str(data_path)})
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    report["checks"].append({"name": "dataset_exists", "ok": True, "detail": str(data_path)})
    df = load_marketing_data(data_path)
    issues = validate_marketing_data(df)
    summary = get_dataset_summary(df)
    report["checks"].append(
        {
            "name": "data_load",
            "ok": True,
            "detail": f"rows={summary['rows']} cols={summary['columns']}",
        }
    )
    report["checks"].append({"name": "data_validation", "ok": len(issues) == 0, "detail": issues})

    prepared = prepare_data(df)
    report["checks"].append(
        {
            "name": "preprocessing",
            "ok": prepared.X_train_proc.shape[0] > 0 and prepared.X_train_proc.shape[1] > 0,
            "detail": {
                "train_rows": int(prepared.X_train_proc.shape[0]),
                "test_rows": int(prepared.X_test_proc.shape[0]),
                "features": int(prepared.X_train_proc.shape[1]),
            },
        }
    )

    required_files = [
        "src/data/loader.py",
        "src/preprocessing/cleaner.py",
        "src/model/transformer_model.py",
        "src/web/app.py",
        "src/web/templates/index.html",
        "Makefile",
        "requirements.txt",
    ]
    missing = [f for f in required_files if not (ROOT / f).exists()]
    report["checks"].append({"name": "required_files", "ok": len(missing) == 0, "detail": missing})

    if any(not c["ok"] for c in report["checks"]):
        report["status"] = "warn"

    out = ROOT / "reports" / "audit_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
