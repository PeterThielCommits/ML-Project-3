"""The simulator's pages, API and startup checks."""

import json
import re
from math import exp

import joblib
import pytest

from approval_lab.data import FEATURES
from approval_lab.presets import PRESETS
from approval_lab.web import SECURITY_HEADERS, create_app


def test_serving_and_explanations_reconstruct_probability(client):
    assert client.get("/").status_code == 200
    assert client.get("/healthz").json == {"status": "ready"}
    assert client.get("/research/metrics.json").status_code == 200
    response = client.post("/api/predict", json=PRESETS["Missing fields"])
    assert response.status_code == 200
    payload = response.json
    assert response.headers["Cache-Control"] == "no-store"
    assert payload["missing"] == ["A2", "A6", "A14"]
    assert {part["field"] for part in payload["contributions"]} == set(FEATURES)
    log_odds = payload["intercept"] + sum(part["log_odds"] for part in payload["contributions"])
    assert payload["probability"] == pytest.approx(1 / (1 + exp(-log_odds)))


@pytest.mark.parametrize("record", [{}, {"A2": True}, {"A1": "new"}, {"A16": "+"}, ["A1"]])
def test_invalid_prediction_inputs_return_json(client, record):
    response = client.post("/api/predict", json=record)
    assert response.status_code == 400
    assert response.json["error"]


@pytest.mark.parametrize("path", ["/", "/healthz", "/missing"])
def test_security_headers_on_every_response(client, path):
    headers = client.get(path).headers
    for name, value in SECURITY_HEADERS.items():
        assert headers[name] == value


def test_policy_forbids_inline_script(client):
    policy = client.get("/").headers["Content-Security-Policy"]
    assert "unsafe-inline" not in policy
    assert "script-src 'self'" in policy


def test_only_predictions_disable_caching(client):
    assert client.get("/").headers.get("Cache-Control") != "no-store"


def test_oversized_request(client):
    response = client.post("/api/predict", data="x" * 9000, content_type="application/json")
    assert response.status_code == 413
    assert "8 KiB" in response.json["error"]


@pytest.mark.parametrize("body", ["{", "null", "3", '"text"', ""])
def test_malformed_json(client, body):
    response = client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 400
    assert "JSON object" in response.json["error"]


def test_form_encoding_is_rejected(client):
    assert client.post("/api/predict", data={"A2": "3"}).status_code == 400


def test_get_on_predict_explains_the_method(client):
    response = client.get("/api/predict")
    assert response.status_code == 405
    assert response.json["error"]
    assert "POST" in response.headers["Allow"]


def test_other_wrong_methods_stay_html(client):
    response = client.post("/healthz")
    assert response.status_code == 405
    assert not response.is_json


def test_contributions_are_ordered_by_magnitude(client):
    parts = client.post("/api/predict", json=PRESETS["Profile A"]).json["contributions"]
    sizes = [abs(part["log_odds"]) for part in parts]
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("name", list(PRESETS))
def test_outcome_follows_cutoff(client, name):
    payload = client.post("/api/predict", json=PRESETS[name]).json
    approved = payload["probability"] >= payload["cutoff"]
    assert payload["outcome"] == ("approval" if approved else "rejection")


def test_single_field_is_enough(client):
    payload = client.post("/api/predict", json={"A9": "t"}).json
    assert len(payload["missing"]) == len(FEATURES) - 1


def test_home_lists_every_preset(client):
    page = client.get("/").get_data(as_text=True)
    for name in PRESETS:
        assert f'data-preset="{name}"' in page


def test_home_labels_every_field(client):
    page = client.get("/").get_data(as_text=True)
    for field in FEATURES:
        assert f'for="{field}"' in page
        assert f'id="{field}"' in page


def test_home_embeds_the_initial_score(client):
    page = client.get("/").get_data(as_text=True)
    raw = re.search(r"data-initial='([^']*)'", page).group(1)
    expected = client.post("/api/predict", json=PRESETS["Profile A"]).json
    assert json.loads(raw)["probability"] == pytest.approx(expected["probability"])


@pytest.mark.parametrize("name", ["lab.css", "lab.js", "icon.png"])
def test_static_assets(client, name):
    with client.get(f"/static/{name}") as response:
        assert response.status_code == 200


def test_evaluation_figure_is_served(client):
    with client.get("/research/evaluation.png") as response:
        assert response.mimetype == "image/png"


@pytest.mark.parametrize("name", ["findings.md", "../pyproject.toml", "model.joblib"])
def test_other_files_are_not_served(client, name):
    assert client.get(f"/research/{name}").status_code == 404


def test_reports_directory_can_be_changed(client, monkeypatch, tmp_path):
    (tmp_path / "metrics.json").write_text('{"seed": 7}')
    monkeypatch.setenv("APPROVAL_REPORTS", str(tmp_path))
    with client.get("/research/metrics.json") as response:
        assert response.get_json() == {"seed": 7}


def test_missing_model_stops_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("APPROVAL_MODEL", str(tmp_path / "absent.joblib"))
    with pytest.raises(SystemExit, match="Train the model first"):
        create_app()


def test_corrupt_model_stops_startup(monkeypatch, tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not a model")
    monkeypatch.setenv("APPROVAL_MODEL", str(path))
    with pytest.raises(SystemExit, match="Cannot read the model artifact"):
        create_app()


@pytest.mark.parametrize("bundle", [{"version": 2}, {}, ["not", "a", "bundle"]])
def test_unsupported_model_stops_startup(monkeypatch, tmp_path, bundle):
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setenv("APPROVAL_MODEL", str(path))
    with pytest.raises(SystemExit, match="Unsupported model artifact"):
        create_app()


def test_other_sklearn_version_stops_startup(experiment, monkeypatch, tmp_path):
    path = tmp_path / "model.joblib"
    stale = {**experiment, "report": {**experiment["report"], "scikit_learn": "0.0"}}
    joblib.dump(stale, path)
    monkeypatch.setenv("APPROVAL_MODEL", str(path))
    with pytest.raises(SystemExit, match="another scikit-learn"):
        create_app()
