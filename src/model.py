from typing import Optional, Union

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from optuna.pruners import WilcoxonPruner
from optuna.samplers import TPESampler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import RANDOM_SEED, LightGBMConfig, OptunaConfig


def create_objective(
    X: Union[pd.DataFrame, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    fixed_config: LightGBMConfig,
    n_folds: int,
):
    is_dataframe = isinstance(X, pd.DataFrame)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": fixed_config.n_estimators,
            "max_depth": fixed_config.max_depth,
            "subsample": fixed_config.subsample,
            "subsample_freq": fixed_config.subsample_freq,
            "colsample_bytree": fixed_config.colsample_bytree,
            "is_unbalance": fixed_config.is_unbalance,
            "reg_alpha": fixed_config.reg_alpha,
            "reg_lambda": fixed_config.reg_lambda,
            "min_child_samples": fixed_config.min_child_samples,
            "random_state": fixed_config.random_state,
            "verbose": -1,
            "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.1, log=True),
        }

        cv = StratifiedGroupKFold(
            n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED
        )
        scores = []

        fold_splits = list(cv.split(X, y, groups))
        fold_order = np.random.permutation(len(fold_splits))

        for step, fold_idx in enumerate(fold_order):
            train_idx, val_idx = fold_splits[fold_idx]
            if is_dataframe:
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            else:
                X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = LGBMClassifier(**params)

            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="auc",
            )

            y_pred_proba = model.predict_proba(X_val)[:, 1]
            fold_auc = roc_auc_score(y_val, y_pred_proba)
            scores.append(fold_auc)

            trial.report(fold_auc, step)

            if trial.should_prune():
                raise optuna.TrialPruned()

        return np.mean(scores)

    return objective


def optimize_hyperparameters(
    X: Union[pd.DataFrame, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    fixed_config: LightGBMConfig,
    optuna_config: OptunaConfig,
    db_path: Optional[str] = None,
    show_progress: bool = True,
) -> tuple[dict, optuna.Study]:
    sampler = TPESampler(multivariate=True, seed=RANDOM_SEED)
    pruner = WilcoxonPruner(p_threshold=0.1)

    storage = f"sqlite:///{db_path}" if db_path else None

    study = optuna.create_study(
        study_name=optuna_config.study_name,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    objective = create_objective(X, y, groups, fixed_config, optuna_config.n_cv_folds)

    study.optimize(
        objective,
        n_trials=optuna_config.n_trials,
        show_progress_bar=show_progress,
    )

    return study.best_params, study


def train_final_model(
    X: Union[pd.DataFrame, np.ndarray],
    y: np.ndarray,
    fixed_config: LightGBMConfig,
    best_params: dict,
) -> LGBMClassifier:
    params = {
        "n_estimators": fixed_config.n_estimators,
        "max_depth": fixed_config.max_depth,
        "subsample": fixed_config.subsample,
        "subsample_freq": fixed_config.subsample_freq,
        "colsample_bytree": fixed_config.colsample_bytree,
        "is_unbalance": fixed_config.is_unbalance,
        "reg_alpha": fixed_config.reg_alpha,
        "reg_lambda": fixed_config.reg_lambda,
        "min_child_samples": fixed_config.min_child_samples,
        "random_state": fixed_config.random_state,
        "verbose": -1,
        **best_params,
    }

    model = LGBMClassifier(**params)
    model.fit(X, y)
    return model


def cross_validate_model(
    X: Union[pd.DataFrame, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    fixed_config: LightGBMConfig,
    best_params: dict,
    n_folds: int = 5,
) -> tuple[list[float], list[LGBMClassifier], list[np.ndarray]]:
    is_dataframe = isinstance(X, pd.DataFrame)
    params = {
        "n_estimators": fixed_config.n_estimators,
        "max_depth": fixed_config.max_depth,
        "subsample": fixed_config.subsample,
        "subsample_freq": fixed_config.subsample_freq,
        "colsample_bytree": fixed_config.colsample_bytree,
        "is_unbalance": fixed_config.is_unbalance,
        "reg_alpha": fixed_config.reg_alpha,
        "reg_lambda": fixed_config.reg_lambda,
        "min_child_samples": fixed_config.min_child_samples,
        "random_state": fixed_config.random_state,
        "verbose": -1,
        **best_params,
    }

    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    scores = []
    models = []
    oof_predictions = np.zeros(len(y))

    for train_idx, val_idx in cv.split(X, y, groups):
        if is_dataframe:
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        else:
            X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)

        y_pred_proba = model.predict_proba(X_val)[:, 1]
        oof_predictions[val_idx] = y_pred_proba

        fold_auc = roc_auc_score(y_val, y_pred_proba)
        scores.append(fold_auc)
        models.append(model)

    return scores, models, [oof_predictions]
