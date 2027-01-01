"""Run the frozen evaluation protocol and write a local scoring artifact."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import matplotlib
import pandas as pd
from matplotlib.axes import Axes
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from .data import DATA_DIGEST, FEATURES, ROOT, load_data
from .evaluation import (
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    choose_cutoff,
    operating_point,
    ranking,
    uncertainty,
)
from .model import ARTIFACT_VERSION, GRID, SEED, logistic_pipeline

ARTIFACT = ROOT / "artifacts" / "model.joblib"
REPORTS = ROOT / "reports"


FOLDS = 5
TEST_SHARE = 0.25


def grid_search() -> GridSearchCV:
    """Build the inner search scored by average precision."""
    return GridSearchCV(
        logistic_pipeline(),
        GRID,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + 1),
        error_score="raise",
    )


def stress_test(
    pipeline: Pipeline,
    features: pd.DataFrame,
    labels: pd.Series,
    scores: np.ndarray,
    cutoff: float,
) -> list[dict]:
    """Blank one field at a time and measure how the holdout results move."""
    baseline = ranking(labels, scores)["average_precision"]
    results = []
    for field in FEATURES:
        masked = pipeline.predict_proba(features.assign(**{field: np.nan}))[:, 1]
        results.append(
            {
                "field": field,
                "ap_delta": ranking(labels, masked)["average_precision"] - baseline,
                "decision_changes": int(np.count_nonzero((masked >= cutoff) != (scores >= cutoff))),
                "mean_score_shift": float(np.mean(np.abs(masked - scores))),
            }
        )
    return sorted(results, key=lambda result: result["ap_delta"])


def data_summary(
    x: pd.DataFrame, y: pd.Series, x_dev: pd.DataFrame, x_test: pd.DataFrame, y_test: pd.Series
) -> dict:
    """Describe the snapshot and its split."""
    return {
        "sha256": DATA_DIGEST,
        "rows": len(x),
        "positives": int(y.sum()),
        "missing_rows": int(x.isna().any(axis=1).sum()),
        "missing_by_field": {field: int(x[field].isna().sum()) for field in FEATURES},
        "development_rows": len(x_dev),
        "test_rows": len(x_test),
        "test_positives": int(y_test.sum()),
    }


def grid_results(search: GridSearchCV) -> list[dict]:
    """List every candidate with its cross-validated average precision."""
    results = search.cv_results_
    return [
        {"parameters": p, "mean_ap": float(mean), "std_ap": float(std)}
        for p, mean, std in zip(
            results["params"],
            results["mean_test_score"],
            results["std_test_score"],
            strict=True,
        )
    ]


def development_scores(x_dev: pd.DataFrame, y_dev: pd.Series) -> np.ndarray:
    """Score each development row with a search that never saw it."""
    outer = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + 2)
    scores = cross_val_predict(grid_search(), x_dev, y_dev, cv=outer, method="predict_proba")
    return scores[:, 1]


def fit() -> tuple[dict, np.ndarray, np.ndarray, list[dict]]:
    """Run the protocol and return the model bundle plus holdout and sweep data."""
    x, y = load_data()
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=TEST_SHARE, stratify=y, random_state=SEED
    )
    dev_scores = development_scores(x_dev, y_dev)
    cutoff, sweep = choose_cutoff(y_dev, dev_scores)

    search = grid_search().fit(x_dev, y_dev)
    pipeline = search.best_estimator_
    fixed = logistic_pipeline().fit(x_dev, y_dev)
    prior = DummyClassifier(strategy="prior").fit(x_dev, y_dev)
    scores = pipeline.predict_proba(x_test)[:, 1]
    fixed_scores = fixed.predict_proba(x_test)[:, 1]
    prior_scores = prior.predict_proba(x_test)[:, 1]
    report = {
        "data": data_summary(x, y, x_dev, x_test, y_test),
        "seed": SEED,
        "scikit_learn": sklearn.__version__,
        "selection": {
            "best_parameters": search.best_params_,
            "mean_cv_ap": float(search.best_score_),
            "grid": grid_results(search),
            "threshold_development": operating_point(y_dev, dev_scores, cutoff),
        },
        "holdout": {
            "prior": ranking(y_test, prior_scores),
            "fixed_logistic": ranking(y_test, fixed_scores),
            "tuned_logistic": ranking(y_test, scores),
            "intervals_95": uncertainty(y_test, scores, fixed_scores, SEED + 3),
            "at_default": operating_point(y_test, scores, 0.50),
            "at_selected": operating_point(y_test, scores, cutoff),
            "masked_fields": stress_test(pipeline, x_test, y_test, scores, cutoff),
        },
    }
    bundle = {"version": ARTIFACT_VERSION, "model": pipeline, "report": report}
    return bundle, y_test.to_numpy(), scores, sweep


def save_report(report: dict, reports: Path) -> None:
    """Write the metrics as indented JSON."""
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def plot_precision_recall(axis: Axes, y: np.ndarray, scores: np.ndarray, color: str) -> None:
    """Draw precision against recall with the prevalence line."""
    precision, recall, _ = precision_recall_curve(y, scores)
    axis.step(recall, precision, where="post", color=color)
    axis.axhline(y.mean(), color="#6a7585", linestyle=":", label="Class prevalence")
    axis.set(xlabel="Recall", ylabel="Precision", title="Holdout precision–recall")
    axis.legend(frameon=False, fontsize=8, loc="lower left")


def plot_roc(axis: Axes, y: np.ndarray, scores: np.ndarray, color: str) -> None:
    """Draw the ROC curve with the chance diagonal."""
    fpr, tpr, _ = roc_curve(y, scores)
    axis.plot(fpr, tpr, color=color)
    axis.plot([0, 1], [0, 1], color="#6a7585", linestyle=":")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Holdout ROC")


def plot_cost(axis: Axes, sweep: list[dict], cutoff: float, color: str) -> None:
    """Draw error cost by cutoff and mark the selected one."""
    axis.plot([p["cutoff"] for p in sweep], [p["cost"] for p in sweep], color=color)
    axis.axvline(cutoff, color="#a53c22", linestyle=":", label=f"Selected {cutoff:.2f}")
    axis.set(
        xlabel="Cutoff",
        ylabel=f"Error cost ({FALSE_POSITIVE_COST} FP + {FALSE_NEGATIVE_COST} FN)",
        title="Development cutoff sweep",
    )
    axis.legend(frameon=False, fontsize=8)


def save_figure(
    path: Path, y: np.ndarray, scores: np.ndarray, sweep: list[dict], cutoff: float
) -> None:
    """Draw the three evaluation panels side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), layout="constrained")
    color = "#304ab4"
    plot_precision_recall(axes[0], y, scores, color)
    plot_roc(axes[1], y, scores, color)
    plot_cost(axes[2], sweep, cutoff, color)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_artifact(bundle: dict, path: Path) -> None:
    """Write the bundle atomically so a server never reads a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        joblib.dump(bundle, pending, compress=3)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    """Train, then write the reports and the model artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT, help="model output file")
    parser.add_argument("--reports", type=Path, default=REPORTS, help="report directory")
    args = parser.parse_args(argv)

    bundle, labels, scores, sweep = fit()
    report = bundle["report"]
    save_report(report, args.reports)
    cutoff = report["holdout"]["at_selected"]["cutoff"]
    save_figure(args.reports / "evaluation.png", labels, scores, sweep, cutoff)
    save_artifact(bundle, args.artifact)

    result = report["holdout"]["tuned_logistic"]
    print(f"Holdout AP {result['average_precision']:.3f} | ROC AUC {result['roc_auc']:.3f}")
    print(f"Cutoff {cutoff:.2f} | Artifact {args.artifact} | Reports {args.reports}")


if __name__ == "__main__":
    main()
