import json

import numpy as np
import pandas as pd
import pytest

from opciones import tracking


def test_run_writes_json_and_index(tmp_path):
    with tracking.run("prueba", params={"lr": 0.1}, features=["a", "b"], base_dir=tmp_path) as r:
        with r.step("fit"):
            pass
        r.log_metrics(error_mediano=np.float64(0.12))
        r.log_data(n_acciones=480)
    files = list(tmp_path.glob("*_prueba.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data["status"] == "ok" and data["n_features"] == 2
    assert "fit" in data["timings_s"] and data["metrics"]["error_mediano"] == 0.12
    assert "numpy" in data["env"]["packages"] and data["data"]["n_acciones"] == 480
    idx = pd.read_csv(tmp_path / "index.csv")
    assert idx.loc[0, "name"] == "prueba"


def test_run_records_errors(tmp_path):
    with pytest.raises(ValueError):
        with tracking.run("roto", base_dir=tmp_path):
            raise ValueError("x")
    data = json.loads(next(tmp_path.glob("*_roto.json")).read_text(encoding="utf-8"))
    assert data["status"].startswith("error")


def test_log_decision(tmp_path):
    tracking.log_decision("umbral", "2% de faltantes", evidencia={"p": np.float64(0.01)},
                          params={"umbral": 2}, alternativas=["5%"], base_dir=tmp_path)
    assert "umbral" in (tmp_path / "decisiones.md").read_text(encoding="utf-8")
    line = json.loads((tmp_path / "decisiones.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["evidencia"]["p"] == 0.01


def test_fingerprint_changes_with_one_value():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    df2 = df.copy()
    df2.loc[1, "a"] = 2.0000001
    assert tracking.fingerprint(df) != tracking.fingerprint(df2)
