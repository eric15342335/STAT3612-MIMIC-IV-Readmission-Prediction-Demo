from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def compute_roc_auc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    return roc_auc_score(y_true, y_pred_proba)


def compute_auprc(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    return average_precision_score(y_true, y_pred_proba)


def plot_pr_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = "Precision-Recall Curve",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    auprc_score = average_precision_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, label=f"PR (AUPRC = {auprc_score:.4f})")
    baseline = np.mean(y_true)
    ax.axhline(
        y=baseline, color="k", linestyle="--", label=f"Baseline ({baseline:.4f})"
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    title: str = "ROC Curve",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc_score:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def compute_shap_values(
    model: LGBMClassifier,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: list[str],
) -> tuple[np.ndarray, shap.Explainer]:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return shap_values, explainer


def plot_shap_summary(
    shap_values: np.ndarray,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: list[str],
    save_path: Optional[Path] = None,
    max_display: int = 30,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X,
        feature_names=feature_names,
        show=False,
        max_display=max_display,
    )

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_feature_importance(
    model: LGBMClassifier,
    feature_names: list[str],
    save_path: Optional[Path] = None,
    max_display: int = 30,
) -> plt.Figure:
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1][:max_display]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(
        range(len(indices)),
        importance[indices],
        align="center",
    )
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance")
    ax.set_title("LightGBM Feature Importance")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def generate_evaluation_report(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    cv_scores: list[float],
    model: LGBMClassifier,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: list[str],
    output_dir: Path,
) -> dict:
    output_dir.mkdir(exist_ok=True)

    auc_score = compute_roc_auc(y_true, y_pred_proba)
    auprc_score = compute_auprc(y_true, y_pred_proba)

    plot_roc_curve(
        y_true,
        y_pred_proba,
        title=f"ROC Curve (AUC = {auc_score:.4f})",
        save_path=output_dir / "roc_curve.png",
    )

    plot_pr_curve(
        y_true,
        y_pred_proba,
        title=f"Precision-Recall Curve (AUPRC = {auprc_score:.4f})",
        save_path=output_dir / "pr_curve.png",
    )

    plot_feature_importance(
        model,
        feature_names,
        save_path=output_dir / "feature_importance.png",
    )

    shap_values, _ = compute_shap_values(model, X, feature_names)
    plot_shap_summary(
        shap_values,
        X,
        feature_names,
        save_path=output_dir / "shap_summary.png",
    )

    importance = model.feature_importances_
    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importance}
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)

    report = {
        "overall_auc": auc_score,
        "overall_auprc": auprc_score,
        "cv_scores": cv_scores,
        "cv_mean_auc": np.mean(cv_scores),
        "cv_std_auc": np.std(cv_scores),
        "n_features": len(feature_names),
    }

    report_df = pd.DataFrame([report])
    report_df.to_csv(output_dir / "evaluation_report.csv", index=False)

    plt.close("all")

    return report
