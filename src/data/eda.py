"""Exploratory Data Analysis (EDA) script generating figures and summary statistics."""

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

matplotlib.use("Agg")

from src.config import (
    get_logger,
    load_model_config,
    load_params,
    resolve_project_path,
)
from src.data.validate_data import load_dataset, validate_dataframe

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
CATEGORY_ORDER = ["At Risk", "Average", "Good", "Excellent"]
CATEGORY_COLORS = {
    "At Risk": "#d62728",
    "Average": "#ff7f0e",
    "Good": "#1f77b4",
    "Excellent": "#2ca02c",
}


def map_grade_to_category(
    grades: pd.Series,
    thresholds: dict[str, list[int]] | None = None,
) -> pd.Series:
    """Map numeric G3 scores (0-20) to performance categories from params.yaml."""
    if thresholds is None:
        thresholds = load_params()["target"]["performance_thresholds"]

    def _classify(score: float) -> str:
        for label in CATEGORY_ORDER:
            low, high = thresholds[label]
            if low <= score <= high:
                return label
        raise ValueError(f"Grade {score} falls outside configured thresholds: {thresholds}")

    return grades.map(_classify)


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Save figure tightly and close it to prevent memory leaks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved EDA figure: %s", output_path)


def plot_grade_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot distributions of G1, G2, and final grade G3."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    palette = ["#4c72b0", "#55a868", "#c44e52"]
    for ax, col, color in zip(axes, ["G1", "G2", "G3"], palette):
        sns.histplot(df[col], bins=21, binrange=(-0.5, 20.5), kde=True, color=color, ax=ax)
        mean_val = df[col].mean()
        ax.axvline(mean_val, color="black", linestyle="--", linewidth=1.2, label=f"Mean: {mean_val:.2f}")
        ax.set_title(f"{col} Grade Distribution")
        ax.set_xlabel("Grade (0-20)")
        ax.set_ylabel("Student Count")
        ax.legend()
    fig.suptitle("Academic Period Grade Distributions (G1, G2, G3)", fontsize=14, y=1.02)
    out = figures_dir / "grade_distribution.png"
    _save_figure(fig, out)
    return out


def plot_studytime_distribution(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot weekly study-time category counts and final grade boxplots."""
    study_labels = {
        1: "1 (<2 hrs)",
        2: "2 (2-5 hrs)",
        3: "3 (5-10 hrs)",
        4: "4 (>10 hrs)",
    }
    plot_df = df.copy()
    plot_df["studytime_label"] = plot_df["studytime"].map(study_labels)
    order = [study_labels[k] for k in sorted(study_labels)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.countplot(data=plot_df, x="studytime_label", order=order, hue="studytime_label", legend=False, palette="Blues_d", ax=axes[0])
    axes[0].set_title("Study-Time Category Distribution")
    axes[0].set_xlabel("Weekly Study Time")
    axes[0].set_ylabel("Number of Students")
    axes[0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=plot_df, x="studytime_label", y="G3", order=order, hue="studytime_label", legend=False, palette="Blues", ax=axes[1])
    axes[1].set_title("Final Grade (G3) by Weekly Study Time")
    axes[1].set_xlabel("Weekly Study Time")
    axes[1].set_ylabel("Final Grade (G3)")
    axes[1].tick_params(axis="x", rotation=15)

    out = figures_dir / "studytime_distribution.png"
    _save_figure(fig, out)
    return out


def plot_absences_vs_final_grade(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot absences against final grade G3 with trend line."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.regplot(
        data=df,
        x="absences",
        y="G3",
        scatter_kws={"alpha": 0.6, "color": "#2b5c8f"},
        line_kws={"color": "#d62728", "linewidth": 2},
        ax=ax,
    )
    ax.set_title("School Absences vs. Final Grade (G3)")
    ax.set_xlabel("Number of School Absences (UCI Feature)")
    ax.set_ylabel("Final Grade (G3)")
    out = figures_dir / "absences_vs_final_grade.png"
    _save_figure(fig, out)
    return out


def plot_previous_grades_vs_final_grade(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot G1 and G2 against final grade G3."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, color in zip(axes, ["G1", "G2"], ["#1f77b4", "#2ca02c"]):
        sns.regplot(
            data=df,
            x=col,
            y="G3",
            scatter_kws={"alpha": 0.6, "color": color},
            line_kws={"color": "#d62728", "linewidth": 2},
            ax=ax,
        )
        corr = df[col].corr(df["G3"])
        ax.set_title(f"{col} vs. Final Grade G3 (r = {corr:.3f})")
        ax.set_xlabel(f"{col} Grade (0-20)")
        ax.set_ylabel("Final Grade G3 (0-20)")
    out = figures_dir / "previous_grades_vs_final_grade.png"
    _save_figure(fig, out)
    return out


def plot_correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> Path:
    """Plot correlation heatmap for all numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Numeric Feature Correlation Heatmap", fontsize=14)
    out = figures_dir / "correlation_heatmap.png"
    _save_figure(fig, out)
    return out


def plot_performance_category_distribution(
    df: pd.DataFrame,
    thresholds: dict[str, list[int]],
    figures_dir: Path,
) -> Path:
    """Plot distribution of derived performance categories."""
    categories = map_grade_to_category(df["G3"], thresholds=thresholds)
    counts = categories.value_counts().reindex(CATEGORY_ORDER, fill_value=0)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = [CATEGORY_COLORS[label] for label in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", alpha=0.88)
    for bar, val in zip(bars, counts.values):
        pct = (val / len(df)) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.set_title("Student Performance Category Distribution (Derived from G3)")
    ax.set_xlabel("Performance Category")
    ax.set_ylabel("Number of Students")
    out = figures_dir / "performance_category_distribution.png"
    _save_figure(fig, out)
    return out


def run_eda(
    input_path: str | Path | None = None,
    figures_dir: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full Exploratory Data Analysis and export figures and summary JSON."""
    params = load_params()
    model_cfg = load_model_config()
    data_cfg = params["data"]
    thresholds = params["target"]["performance_thresholds"]

    raw_file = input_path or data_cfg["raw_file"]
    delimiter = data_cfg.get("delimiter", ";")
    df = load_dataset(raw_file, delimiter=delimiter)
    validate_dataframe(df, schema_mode=data_cfg.get("schema_mode", "uci_absences"), require_target=True)

    fig_dir = resolve_project_path(figures_dir or model_cfg["paths"]["figures_dir"])
    eval_dir = resolve_project_path(model_cfg["paths"]["evaluation_dir"])

    generated_figures = [
        str(plot_grade_distribution(df, fig_dir)),
        str(plot_studytime_distribution(df, fig_dir)),
        str(plot_absences_vs_final_grade(df, fig_dir)),
        str(plot_previous_grades_vs_final_grade(df, fig_dir)),
        str(plot_correlation_heatmap(df, fig_dir)),
        str(plot_performance_category_distribution(df, thresholds, fig_dir)),
    ]

    categories = map_grade_to_category(df["G3"], thresholds=thresholds)
    category_counts = {
        label: int((categories == label).sum()) for label in CATEGORY_ORDER
    }

    numeric_corr = df.select_dtypes(include=[np.number]).corr()["G3"].drop("G3")
    top_correlations = {
        col: round(float(val), 4)
        for col, val in numeric_corr.reindex(
            numeric_corr.abs().sort_values(ascending=False).index
        ).items()
    }

    summary = {
        "dataset": str(raw_file),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "zero_g3_count": int((df["G3"] == 0).sum()),
        "g3_stats": {
            "mean": round(float(df["G3"].mean()), 3),
            "std": round(float(df["G3"].std()), 3),
            "min": int(df["G3"].min()),
            "median": float(df["G3"].median()),
            "max": int(df["G3"].max()),
        },
        "absences_stats": {
            "mean": round(float(df["absences"].mean()), 3),
            "median": float(df["absences"].median()),
            "max": int(df["absences"].max()),
        },
        "performance_category_counts": category_counts,
        "correlations_with_G3": top_correlations,
        "generated_figures": generated_figures,
    }

    out_summary = (
        resolve_project_path(summary_path)
        if summary_path
        else eval_dir / "eda_summary.json"
    )
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved EDA summary to %s", out_summary)
    return summary


def main() -> None:
    """CLI entrypoint for running Exploratory Data Analysis."""
    parser = argparse.ArgumentParser(description="Run EDA on student performance data.")
    parser.add_argument("--input", type=str, default=None, help="Input CSV file path.")
    parser.add_argument("--figures-dir", type=str, default=None, help="Output directory for figures.")
    parser.add_argument("--summary", type=str, default=None, help="Output JSON summary path.")
    args = parser.parse_args()
    run_eda(
        input_path=args.input,
        figures_dir=args.figures_dir,
        summary_path=args.summary,
    )


if __name__ == "__main__":
    main()
