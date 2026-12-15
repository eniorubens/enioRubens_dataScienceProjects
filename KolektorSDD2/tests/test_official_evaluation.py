import numpy as np
import pytest

from kolektorsdd2.evaluation import save_threshold_rule, write_scores
from kolektorsdd2.official_evaluation import verify_validation


def test_validation_verification_rejects_a_sub_tolerance_alert_change(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rule = {
        "mode": "threshold", "zero_alerts": False, "threshold": 0.5,
        "max_fpr": 0.05, "alert_rule": "score >= threshold",
    }
    run = tmp_path / "outputs" / "experimentos" / "example"
    reference = [{"image": "train/1.png", "score": 0.5}]
    write_scores(run / "escores_validacao.csv", reference)
    save_threshold_rule(run / "limiar.json", rule)
    (run / "metricas.json").write_text("{}", encoding="utf-8")
    model = {"run_id": run.name, "threshold_rule": rule}
    assert verify_validation(model, reference, {})["alert_mismatches"] == 0

    changed = [{"image": "train/1.png", "score": float(np.nextafter(0.5, 0.0))}]
    with pytest.raises(ValueError, match=r"alerts differ.*train/1.png"):
        verify_validation(model, changed, {})
