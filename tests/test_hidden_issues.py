"""The public data-issue list never names a hidden model input."""
import json

from ufcpredictor import db, services


def test_a_failed_hidden_input_is_reported_without_its_name(tmp_db):
    db.record_issue("fightmatrix", "error", "step_failed", "Update step 'fightmatrix' failed: SourceUnavailableError: www.fightmatrix.com",
                    {"traceback": "fightmatrix.py"})
    db.record_issue("espn", "warning", "slow", "ESPN was slow", None)
    out = services.issues()
    assert len(out) == 2 and "fightmatrix" not in json.dumps(out).lower()
    assert any(r["component"] == "espn" and r["message"] == "ESPN was slow" for r in out)
    assert any(r["severity"] == "error" for r in out)
