"""Shared fixtures: the experiment is fitted once per test session."""

import joblib
import pytest

from approval_lab.train import fit
from approval_lab.web import create_app


@pytest.fixture(scope="session")
def fitted():
    return fit()


@pytest.fixture(scope="session")
def experiment(fitted):
    return fitted[0]


@pytest.fixture(scope="session")
def model_path(experiment, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(experiment, path)
    return path


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("APPROVAL_MODEL", str(model_path))
    return create_app().test_client()
