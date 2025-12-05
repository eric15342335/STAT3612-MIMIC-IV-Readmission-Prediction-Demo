import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

from src.config import RANDOM_SEED, FeatureSelectionConfig


def remove_zero_variance(
    X: pd.DataFrame, threshold: float = 0.0
) -> tuple[pd.DataFrame, list[str]]:
    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    selected_cols = X.columns[selector.get_support()].tolist()
    return X[selected_cols], selected_cols


def remove_high_correlation(
    X: pd.DataFrame, threshold: float = 0.99, show_progress: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    cols = X.columns.tolist()
    n_cols = len(cols)

    if n_cols == 0:
        return X, []

    corr_result = spearmanr(X.values)
    corr_matrix = np.abs(corr_result.statistic)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    cols_to_drop = set()
    for i in range(n_cols):
        if i in cols_to_drop:
            continue
        for j in range(i + 1, n_cols):
            if j in cols_to_drop:
                continue
            if corr_matrix[i, j] >= threshold:
                cols_to_drop.add(j)

    selected_cols = [col for idx, col in enumerate(cols) if idx not in cols_to_drop]
    return X[selected_cols], selected_cols


def permutation_importance_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    config: FeatureSelectionConfig,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    model = LGBMClassifier(
        n_estimators=config.lgbm_n_estimators,
        subsample=config.lgbm_subsample,
        colsample_bytree=config.lgbm_colsample_bytree,
        is_unbalance=True,
        random_state=RANDOM_SEED,
        verbose=-1,
    )

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_idx, val_idx = next(cv.split(X, y, groups))

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    model.fit(X_train, y_train)

    perm_importance = permutation_importance(
        model,
        X_val,
        y_val,
        n_repeats=5,
        random_state=RANDOM_SEED,
        scoring="roc_auc",
    )

    importance_mean = perm_importance.importances_mean
    selected_mask = importance_mean > 0
    selected_cols = X.columns[selected_mask].tolist()

    return X[selected_cols], selected_cols, importance_mean


def select_features(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    config: FeatureSelectionConfig,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict]:
    selection_info = {}

    X_var, var_cols = remove_zero_variance(X, config.variance_threshold)
    selection_info["variance_threshold"] = {
        "original_cols": len(X.columns),
        "selected_cols": len(var_cols),
        "removed_cols": len(X.columns) - len(var_cols),
    }

    if 0 <= config.spearman_threshold <= 1:
        X_corr, corr_cols = remove_high_correlation(
            X_var, config.spearman_threshold, show_progress
        )
        selection_info["spearman_correlation"] = {
            "original_cols": len(var_cols),
            "selected_cols": len(corr_cols),
            "removed_cols": len(var_cols) - len(corr_cols),
        }
    else:
        X_corr, corr_cols = X_var, var_cols
        selection_info["spearman_correlation"] = {
            "skipped": True,
            "reason": f"threshold {config.spearman_threshold} outside valid range [0, 1]",
        }

    if config.use_permutation_importance:
        X_perm, perm_cols, importances = permutation_importance_selection(
            X_corr, y, groups, config, show_progress
        )
        selection_info["permutation_importance"] = {
            "original_cols": len(corr_cols),
            "selected_cols": len(perm_cols),
            "removed_cols": len(corr_cols) - len(perm_cols),
        }
        selection_info["final_features"] = perm_cols
        selection_info["feature_importances"] = dict(
            zip(corr_cols, importances.tolist())
        )
        return X_perm, selection_info
    else:
        selection_info["permutation_importance"] = {
            "skipped": True,
            "reason": "use_permutation_importance is False",
        }
        selection_info["final_features"] = corr_cols
        return X_corr, selection_info
