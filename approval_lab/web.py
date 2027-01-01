"""Serve the research simulator from a locally trained artifact."""

import os
from pathlib import Path

import joblib
import sklearn
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException, MethodNotAllowed

from .data import CATEGORIES, FEATURES, NUMERIC, ROOT, record_frame
from .model import ARTIFACT_VERSION, explain
from .presets import PRESETS

ARTIFACT = ROOT / "artifacts" / "model.joblib"


MAX_BODY_BYTES = 8 * 1024


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
    ),
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(), geolocation=(), microphone=()",
}


def load_bundle(path: Path) -> dict:
    """Read a locally trained model bundle and refuse unusable ones."""
    if not path.is_file():
        raise SystemExit("Train the model first: uv run --locked python -m approval_lab.train")
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise SystemExit(f"Cannot read the model artifact. Retrain it. ({exc})") from exc
    if not isinstance(bundle, dict) or bundle.get("version") != ARTIFACT_VERSION:
        raise SystemExit("Unsupported model artifact. Retrain with the current code.")
    if bundle["report"]["scikit_learn"] != sklearn.__version__:
        raise SystemExit("The artifact was trained with another scikit-learn. Retrain it.")
    return bundle


def create_app() -> Flask:
    """Build the simulator application around the trained artifact."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    path = Path(os.environ.get("APPROVAL_MODEL", ARTIFACT))
    bundle = load_bundle(path)
    report = bundle["report"]
    pipeline = bundle["model"]
    cutoff = report["holdout"]["at_selected"]["cutoff"]

    def score(record: dict) -> dict:
        """Validate, score and explain one record."""
        frame = record_frame(record)
        probability = float(pipeline.predict_proba(frame)[0, 1])
        intercept, contributions = explain(pipeline, frame)
        return {
            "probability": probability,
            "cutoff": cutoff,
            "outcome": "approval" if probability >= cutoff else "rejection",
            "intercept": intercept,
            "contributions": [
                {"field": field, "log_odds": value}
                for field, value in sorted(contributions.items(), key=lambda row: -abs(row[1]))
            ],
            "missing": [field for field in FEATURES if record.get(field) is None],
        }

    @app.get("/")
    def home() -> str:
        """Render the simulator with the first example already scored."""
        return render_template(
            "index.html",
            fields=FEATURES,
            numeric=NUMERIC,
            categories=CATEGORIES,
            presets=PRESETS,
            initial=score(next(iter(PRESETS.values()))),
            report=report,
            cutoff=cutoff,
        )

    @app.post("/api/predict")
    def predict() -> Response | tuple[Response, int]:
        """Score a JSON record."""
        record = request.get_json(silent=True)
        if not isinstance(record, dict):
            return jsonify(error="Send a JSON object with A1–A15 fields."), 400
        try:
            return jsonify(score(record))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.errorhandler(413)
    def too_large(_error: HTTPException) -> tuple[Response, int]:
        """Report the request size limit as JSON."""
        return jsonify(error="Request exceeds the 8 KiB limit."), 413

    @app.errorhandler(405)
    def wrong_method(
        error: MethodNotAllowed,
    ) -> MethodNotAllowed | tuple[Response, int]:
        """Explain the allowed method for the prediction API."""
        if request.path != "/api/predict":
            return error
        response = jsonify(error="Use POST to score a profile.")
        response.headers["Allow"] = ", ".join(error.valid_methods or ["POST"])
        return response, 405

    @app.get("/healthz")
    def health() -> Response:
        """Report that the model is loaded."""
        return jsonify(status="ready")

    @app.get("/research/<any(metrics.json,evaluation.png):filename>")
    def research(filename: str) -> Response:
        """Serve the two published report files."""
        directory = os.environ.get("APPROVAL_REPORTS", ROOT / "reports")
        return send_from_directory(directory, filename)

    @app.after_request
    def security_headers(response: Response) -> Response:
        """Apply the shared headers and keep predictions uncached."""
        response.headers.update(SECURITY_HEADERS)
        if request.path == "/api/predict":
            response.headers["Cache-Control"] = "no-store"
        return response

    return app
