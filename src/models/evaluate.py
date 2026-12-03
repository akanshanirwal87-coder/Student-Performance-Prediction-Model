"""Model evaluation, multi-metric selection, visualization, and reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    root_mean_squared_error,
    recall_score,
)

matplotlib.use("Agg")

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.features.build_features import assert_no_target_leakage
from src.models.model_utils import (
    CLASS_ORDER,
    extract_feature_importances,
    load_model_bundle,
    save_model_bundle,
    update_model_registry,
)

logger = get_logger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def evaluate_classifier(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive classification metrics, confusion matrix, and per-class report."""
    class_labels = labels or CLASS_ORDER
    y_pred = pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    clf_rep = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    at_risk_recall = float(clf_rep.get("At Risk", {}).get("recall", 0.0))

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "at_risk_recall": round(at_risk_recall, 4),
        "confusion_matrix": cm.tolist(),
        "labels": class_labels,
        "classification_report": clf_rep,
    }


def evaluate_regressor(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute regression metrics (MAE, MSE, RMSE, R2) and residuals summary."""
    y_pred = pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(root_mean_squared_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "predictions": [round(float(v), 4) for v in y_pred],
    }


def select_best_classifier(
    clf_results: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Select the best classifier using F1-weighted, F1-macro, At-Risk recall, and generalization."""
    scored: list[tuple[float, str]] = []
    for name, res in clf_results.items():
        metrics = res["metrics"]
        train_f1 = float(res["metadata"].get("train_score", metrics["f1_weighted"]))
        gap = max(0.0, train_f1 - metrics["f1_weighted"])
        composite = (
            0.40 * metrics["f1_weighted"]
            + 0.25 * metrics["f1_macro"]
            + 0.25 * metrics["at_risk_recall"]
            + 0.10 * metrics["accuracy"]
            - 0.15 * gap
        )
        res["selection_composite_score"] = round(float(composite), 4)
        res["generalization_gap"] = round(float(gap), 4)
        scored.append((composite, name))

    scored.sort(reverse=True)
    winner = scored[0][1]
    win_m = clf_results[winner]["metrics"]
    rationale = (
        f"Selected `{winner}` using multi-criteria scoring (weighted F1={win_m['f1_weighted']:.4f}, "
        f"macro F1={win_m['f1_macro']:.4f}, At-Risk recall={win_m['at_risk_recall']:.4f}, "
        f"accuracy={win_m['accuracy']:.4f}, generalization gap={clf_results[winner]['generalization_gap']:.4f}) "
        "rather than accuracy alone, ensuring balanced sensitivity to At-Risk students."
    )
    return winner, rationale


def select_best_regressor(
    reg_results: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Select the best regressor using RMSE, MAE, R2, and train-test generalization gap."""
    scored: list[tuple[float, str]] = []
    for name, res in reg_results.items():
        metrics = res["metrics"]
        train_r2 = float(res["metadata"].get("train_score", metrics["r2"]))
        gap = max(0.0, train_r2 - metrics["r2"])
        # Lower RMSE and MAE are better; higher R2 and smaller gap are better
        composite = metrics["r2"] - 0.15 * metrics["rmse"] - 0.10 * metrics["mae"] - 0.15 * gap
        res["selection_composite_score"] = round(float(composite), 4)
        res["generalization_gap"] = round(float(gap), 4)
        scored.append((composite, name))

    scored.sort(reverse=True)
    winner = scored[0][1]
    win_m = reg_results[winner]["metrics"]
    rationale = (
        f"Selected `{winner}` based on combined error and fit quality "
        f"(RMSE={win_m['rmse']:.4f}, MAE={win_m['mae']:.4f}, R²={win_m['r2']:.4f}, "
        f"generalization gap={reg_results[winner]['generalization_gap']:.4f})."
    )
    return winner, rationale


def _plot_confusion_matrix(
    cm: list[list[int]],
    labels: list[str],
    title: str,
    out_path: Path,
) -> Path:
    """Save a heatmap confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_model_comparison(
    clf_results: dict[str, dict[str, Any]],
    reg_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Save side-by-side comparison charts for classification and regression models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Classification metrics bar chart
    clf_rows = []
    for name, res in clf_results.items():
        m = res["metrics"]
        short_name = name.replace("_classifier", "").replace("_", " ").title()
        for metric_label, key in [
            ("Accuracy", "accuracy"),
            ("Precision (W)", "precision_weighted"),
            ("Recall (W)", "recall_weighted"),
            ("F1 (W)", "f1_weighted"),
            ("At-Risk Recall", "at_risk_recall"),
        ]:
            clf_rows.append(
                {"Model": short_name, "Metric": metric_label, "Score": m[key]}
            )
    clf_df = pd.DataFrame(clf_rows)
    sns.barplot(data=clf_df, x="Metric", y="Score", hue="Model", ax=axes[0], palette="Set2")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Classification Model Comparison (Test Set)")
    axes[0].tick_params(axis="x", rotation=18)

    # Regression metrics bar chart
    reg_rows = []
    for name, res in reg_results.items():
        m = res["metrics"]
        short_name = name.replace("_regressor", "").replace("_", " ").title()
        for metric_label, key in [("MAE", "mae"), ("RMSE", "rmse"), ("R²", "r2")]:
            reg_rows.append(
                {"Model": short_name, "Metric": metric_label, "Value": m[key]}
            )
    reg_df = pd.DataFrame(reg_rows)
    sns.barplot(data=reg_df, x="Metric", y="Value", hue="Model", ax=axes[1], palette="Set1")
    axes[1].set_title("Regression Model Comparison (Test Set)")

    fig.suptitle("Decision Tree vs. Random Forest Evaluation Comparison", fontsize=14, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_regression_actual_vs_predicted(
    y_true: pd.Series,
    reg_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plot predicted vs actual G3 grades for both regression models."""
    fig, axes = plt.subplots(1, len(reg_results), figsize=(13, 5))
    if len(reg_results) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, reg_results.items()):
        preds = res["metrics"]["predictions"]
        r2 = res["metrics"]["r2"]
        rmse = res["metrics"]["rmse"]
        ax.scatter(y_true, preds, alpha=0.7, color="#1f77b4", edgecolor="white")
        ax.plot([0, 20], [0, 20], "r--", linewidth=1.5, label="Ideal y = x")
        short_name = name.replace("_", " ").title()
        ax.set_title(f"{short_name}\n(R² = {r2:.3f}, RMSE = {rmse:.3f})")
        ax.set_xlabel("Actual Final Grade (G3)")
        ax.set_ylabel("Predicted Final Grade (G3)")
        ax.set_xlim(-0.5, 20.5)
        ax.set_ylim(-0.5, 20.5)
        ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_feature_importances(
    clf_imp: pd.DataFrame,
    reg_imp: pd.DataFrame,
    clf_name: str,
    reg_name: str,
    out_path: Path,
) -> Path:
    """Plot top influential features for selected classification and regression models."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    sns.barplot(
        data=clf_imp.head(12),
        x="importance",
        y="feature",
        hue="feature",
        legend=False,
        palette="viridis",
        ax=axes[0],
    )
    axes[0].set_title(f"Top Features — {clf_name.replace('_', ' ').title()}")
    axes[0].set_xlabel("Relative Feature Importance (Predictive Association)")
    axes[0].set_ylabel("Feature")

    sns.barplot(
        data=reg_imp.head(12),
        x="importance",
        y="feature",
        hue="feature",
        legend=False,
        palette="magma",
        ax=axes[1],
    )
    axes[1].set_title(f"Top Features — {reg_name.replace('_', ' ').title()}")
    axes[1].set_xlabel("Relative Feature Importance (Predictive Association)")
    axes[1].set_ylabel("")

    fig.suptitle(
        "Tree-Based Feature Importance (Predictive Association, Not Causal Proof)",
        fontsize=13,
        y=1.02,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _write_selection_report(
    clf_results: dict[str, dict[str, Any]],
    reg_results: dict[str, dict[str, Any]],
    best_clf: str,
    clf_rationale: str,
    best_reg: str,
    reg_rationale: str,
    clf_imp: pd.DataFrame,
    reg_imp: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Generate a markdown model selection and explainability report."""
    lines = [
        "# Model Selection & Evaluation Report",
        "",
        "## 1. Classification Comparison (`performance_category`)",
        "",
        "| Model | Accuracy | Precision (W) | Recall (W) | F1 (W) | F1 (Macro) | At-Risk Recall | CV F1 (W) | Train F1 (W) | Gen. Gap |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in clf_results.items():
        m = res["metrics"]
        meta = res["metadata"]
        lines.append(
            f"| `{name}` | {m['accuracy']:.4f} | {m['precision_weighted']:.4f} | "
            f"{m['recall_weighted']:.4f} | {m['f1_weighted']:.4f} | {m['f1_macro']:.4f} | "
            f"{m['at_risk_recall']:.4f} | {meta.get('cv_best_score', 0):.4f} | "
            f"{meta.get('train_score', 0):.4f} | {res['generalization_gap']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"**Selected Classification Model:** `{best_clf}`",
            "",
            clf_rationale,
            "",
            "## 2. Regression Comparison (`G3` Final Grade 0–20)",
            "",
            "| Model | MAE | MSE | RMSE | R² | CV R² | Train R² | Gen. Gap |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for name, res in reg_results.items():
        m = res["metrics"]
        meta = res["metadata"]
        lines.append(
            f"| `{name}` | {m['mae']:.4f} | {m['mse']:.4f} | {m['rmse']:.4f} | "
            f"{m['r2']:.4f} | {meta.get('cv_best_score', 0):.4f} | "
            f"{meta.get('train_score', 0):.4f} | {res['generalization_gap']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"**Selected Regression Model:** `{best_reg}`",
            "",
            reg_rationale,
            "",
            "## 3. Feature Importance & Interpretability Notes",
            "",
            "> **Important Distinction:** Tree-based feature importance measures how strongly each feature reduces prediction impurity across splits. It reflects **statistical predictive association**, **not causal proof** that changing a single input causes a specific grade.",
            "",
            f"### Top 5 Predictive Features — `{best_clf}`",
        ]
    )
    for _, row in clf_imp.head(5).iterrows():
        lines.append(f"- `{row['feature']}`: {row['importance']:.4f}")

    lines.extend(["", f"### Top 5 Predictive Features — `{best_reg}`"])
    for _, row in reg_imp.head(5).iterrows():
        lines.append(f"- `{row['feature']}`: {row['importance']:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved model selection report to %s", out_path)
    return out_path


def evaluate_all_models(
    processed_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    model_version: str = "v1",
) -> dict[str, Any]:
    """Evaluate all trained candidate models, generate plots, and select winners."""
    params = load_params()
    model_cfg = load_model_config()

    proc_dir = resolve_project_path(processed_dir or params["data"]["processed_dir"])
    art_dir = resolve_project_path(artifacts_dir or model_cfg["paths"]["artifacts_dir"])
    fig_dir = resolve_project_path(model_cfg["paths"]["figures_dir"])
    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])

    test_path = proc_dir / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Processed test split not found at {test_path}. Run preprocess.py first."
        )

    test_df = pd.read_csv(test_path)
    reg_col = params["target"]["regression_column"]
    clf_col = params["target"]["classification_column"]

    X_test = test_df.drop(columns=[reg_col, clf_col])
    y_test_clf = test_df[clf_col]
    y_test_reg = test_df[reg_col]
    assert_no_target_leakage(X_test)

    clf_names = ["decision_tree_classifier", "random_forest_classifier"]
    reg_names = ["decision_tree_regressor", "random_forest_regressor"]

    clf_results: dict[str, dict[str, Any]] = {}
    clf_pipelines: dict[str, Any] = {}
    for name in clf_names:
        pipe, meta = load_model_bundle(art_dir / f"{name}_{model_version}.joblib")
        metrics = evaluate_classifier(pipe, X_test, y_test_clf, labels=CLASS_ORDER)
        clf_results[name] = {"metrics": metrics, "metadata": meta}
        clf_pipelines[name] = pipe
        short = name.replace("_classifier", "")
        _plot_confusion_matrix(
            metrics["confusion_matrix"],
            CLASS_ORDER,
            f"Confusion Matrix — {short.replace('_', ' ').title()}",
            fig_dir / f"confusion_matrix_{short}.png",
        )

    reg_results: dict[str, dict[str, Any]] = {}
    reg_pipelines: dict[str, Any] = {}
    for name in reg_names:
        pipe, meta = load_model_bundle(art_dir / f"{name}_{model_version}.joblib")
        metrics = evaluate_regressor(pipe, X_test, y_test_reg)
        reg_results[name] = {"metrics": metrics, "metadata": meta}
        reg_pipelines[name] = pipe

    best_clf_name, clf_rationale = select_best_classifier(clf_results)
    best_reg_name, reg_rationale = select_best_regressor(reg_results)

    # Persist selected best model bundles
    best_clf_meta = {
        **clf_results[best_clf_name]["metadata"],
        "selected_model": best_clf_name,
        "selection_rationale": clf_rationale,
        "test_metrics": {
            k: v
            for k, v in clf_results[best_clf_name]["metrics"].items()
            if k not in {"confusion_matrix", "classification_report"}
        },
    }
    best_clf_path = save_model_bundle(
        clf_pipelines[best_clf_name],
        art_dir / "best_classifier.joblib",
        metadata=best_clf_meta,
    )

    best_reg_meta = {
        **reg_results[best_reg_name]["metadata"],
        "selected_model": best_reg_name,
        "selection_rationale": reg_rationale,
        "test_metrics": {
            k: v
            for k, v in reg_results[best_reg_name]["metrics"].items()
            if k != "predictions"
        },
    }
    best_reg_path = save_model_bundle(
        reg_pipelines[best_reg_name],
        art_dir / "best_regressor.joblib",
        metadata=best_reg_meta,
    )

    # Extract feature importances
    clf_imp = extract_feature_importances(clf_pipelines[best_clf_name], top_n=20)
    reg_imp = extract_feature_importances(reg_pipelines[best_reg_name], top_n=20)

    # Generate comparison & explainability plots
    _plot_model_comparison(
        clf_results, reg_results, fig_dir / "model_evaluation_comparison.png"
    )
    _plot_regression_actual_vs_predicted(
        y_test_reg, reg_results, fig_dir / "regression_predictions_vs_actual.png"
    )
    _plot_feature_importances(
        clf_imp,
        reg_imp,
        best_clf_name,
        best_reg_name,
        fig_dir / "feature_importance.png",
    )

    # Strip per-sample prediction lists before serializing compact evaluation JSON
    compact_reg_results = {
        name: {
            "metrics": {k: v for k, v in res["metrics"].items() if k != "predictions"},
            "metadata": res["metadata"],
            "selection_composite_score": res["selection_composite_score"],
            "generalization_gap": res["generalization_gap"],
        }
        for name, res in reg_results.items()
    }

    eval_payload = {
        "model_version": model_version,
        "test_rows": int(len(X_test)),
        "classification": {
            "selected_model": best_clf_name,
            "selection_rationale": clf_rationale,
            "models": clf_results,
        },
        "regression": {
            "selected_model": best_reg_name,
            "selection_rationale": reg_rationale,
            "models": compact_reg_results,
        },
    }

    eval_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = eval_dir / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    imp_payload = {
        "classification_model": best_clf_name,
        "classification_importances": clf_imp.to_dict(orient="records"),
        "regression_model": best_reg_name,
        "regression_importances": reg_imp.to_dict(orient="records"),
    }
    (eval_dir / "feature_importance.json").write_text(
        json.dumps(imp_payload, indent=2), encoding="utf-8"
    )

    _write_selection_report(
        clf_results=clf_results,
        reg_results=reg_results,
        best_clf=best_clf_name,
        clf_rationale=clf_rationale,
        best_reg=best_reg_name,
        reg_rationale=reg_rationale,
        clf_imp=clf_imp,
        reg_imp=reg_imp,
        out_path=eval_dir / "model_selection_report.md",
    )

    update_model_registry(
        {
            "active_version": model_version,
            "best_classifier": {
                "model_name": best_clf_name,
                "artifact_path": str(best_clf_path),
                "test_metrics": best_clf_meta["test_metrics"],
            },
            "best_regressor": {
                "model_name": best_reg_name,
                "artifact_path": str(best_reg_path),
                "test_metrics": best_reg_meta["test_metrics"],
            },
        },
        artifacts_dir=art_dir,
    )

    logger.info(
        "Evaluation complete. Selected classifier=%s, Selected regressor=%s",
        best_clf_name,
        best_reg_name,
    )
    return eval_payload


def main() -> None:
    """CLI entrypoint for evaluating trained models."""
    parser = argparse.ArgumentParser(
        description="Evaluate candidate models and select best artifacts."
    )
    parser.add_argument("--processed-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--version", type=str, default="v1")
    args = parser.parse_args()
    evaluate_all_models(
        processed_dir=args.processed_dir,
        artifacts_dir=args.artifacts_dir,
        model_version=args.version,
    )


if __name__ == "__main__":
    main()
