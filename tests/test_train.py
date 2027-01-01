"""The training protocol and its outputs."""

import json
import pickle

import joblib
import pytest

from approval_lab import train
from approval_lab.data import FEATURES
from approval_lab.train import save_artifact, save_figure, save_report


def test_split_sizes(experiment):
    data = experiment["report"]["data"]
    assert (data["development_rows"], data["test_rows"]) == (517, 173)


def test_missing_counts_cover_every_field(experiment):
    counts = experiment["report"]["data"]["missing_by_field"]
    assert tuple(counts) == FEATURES
    assert sum(counts.values()) == 67


def test_best_parameters_top_the_grid(experiment):
    selection = experiment["report"]["selection"]
    best = max(selection["grid"], key=lambda row: row["mean_ap"])
    assert best["parameters"] == selection["best_parameters"]
    assert best["mean_ap"] == pytest.approx(selection["mean_cv_ap"])


def test_prior_baseline_is_uninformative(experiment):
    assert experiment["report"]["holdout"]["prior"]["roc_auc"] == 0.5


def test_model_beats_the_prior(experiment):
    holdout = experiment["report"]["holdout"]
    assert holdout["tuned_logistic"]["average_precision"] > 0.8
    assert holdout["tuned_logistic"]["brier"] < holdout["prior"]["brier"]


@pytest.mark.parametrize("key", ["at_default", "at_selected"])
def test_confusion_counts_cover_holdout(experiment, key):
    point = experiment["report"]["holdout"][key]
    assert point["tn"] + point["fp"] + point["fn"] + point["tp"] == 173


def test_masked_fields_are_sorted_by_impact(experiment):
    rows = experiment["report"]["holdout"]["masked_fields"]
    assert {row["field"] for row in rows} == set(FEATURES)
    deltas = [row["ap_delta"] for row in rows]
    assert deltas == sorted(deltas)


def test_report_round_trips_through_json(experiment):
    report = experiment["report"]
    assert json.loads(json.dumps(report)) == report


def test_save_report(tmp_path):
    target = tmp_path / "nested" / "reports"
    save_report({"seed": 1}, target)
    assert (target / "metrics.json").read_text() == '{\n  "seed": 1\n}\n'


def test_save_artifact_leaves_no_temporary_files(tmp_path):
    path = tmp_path / "out" / "model.joblib"
    save_artifact({"version": 1}, path)
    assert joblib.load(path) == {"version": 1}
    assert list(path.parent.iterdir()) == [path]


def test_failed_write_keeps_previous_artifact(tmp_path):
    path = tmp_path / "model.joblib"
    save_artifact({"version": 1}, path)
    with pytest.raises((AttributeError, TypeError, pickle.PicklingError)):
        save_artifact({"bad": lambda: None}, path)
    assert joblib.load(path) == {"version": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_save_figure_writes_png(fitted, tmp_path):
    _, labels, scores, sweep = fitted
    path = tmp_path / "evaluation.png"
    save_figure(path, labels, scores, sweep, 0.65)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_main_writes_artifact_and_reports(fitted, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "fit", lambda: fitted)
    artifact, reports = tmp_path / "model.joblib", tmp_path / "reports"
    train.main(["--artifact", str(artifact), "--reports", str(reports)])
    assert artifact.is_file()
    assert {path.name for path in reports.iterdir()} == {"metrics.json", "evaluation.png"}
    assert "Holdout AP 0.891" in capsys.readouterr().out


def test_help_describes_options(capsys):
    with pytest.raises(SystemExit):
        train.main(["--help"])
    output = capsys.readouterr().out
    assert "model output file" in output
    assert "report directory" in output
