import pickle

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from sklearn.metrics import roc_auc_score

from src.config import (
    GROUP_COLUMN,
    ID_COLUMN,
    RANDOM_SEED,
    TARGET_COLUMN,
    PipelineConfig,
)
from src.data_loader import (
    aggregate_by_admission,
    load_csv_data,
    load_ehr_data,
    load_notes,
)
from src.evaluation import generate_evaluation_report
from src.feature_selection import select_features
from src.features.ehr_features import engineer_ehr_features
from src.features.imaging_features import (
    engineer_image_embedding_features,
    engineer_imaging_features,
    load_image_embeddings,
)
from src.features.notes_features import engineer_notes_features
from src.model import cross_validate_model, optimize_hyperparameters, train_final_model

console = Console()


def print_feature_list(features: list[str], title: str, max_per_row: int = 4) -> None:
    table = Table(title=title, show_header=False, expand=True)
    for _ in range(max_per_row):
        table.add_column()

    for i in range(0, len(features), max_per_row):
        row = features[i : i + max_per_row]
        while len(row) < max_per_row:
            row.append("")
        table.add_row(*row)

    console.print(table)


def load_or_compute_ehr_imaging_features(
    config: PipelineConfig, force_recompute: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache_dir = config.paths.cache_dir
    train_cache = cache_dir / "train_ehr_imaging_features.parquet"
    valid_cache = cache_dir / "valid_ehr_imaging_features.parquet"
    test_cache = cache_dir / "test_ehr_imaging_features.parquet"

    if (
        not force_recompute
        and train_cache.exists()
        and valid_cache.exists()
        and test_cache.exists()
    ):
        console.print("[green]Loading cached EHR & imaging features...[/green]")
        return (
            pd.read_parquet(train_cache),
            pd.read_parquet(valid_cache),
            pd.read_parquet(test_cache),
        )

    console.print("[yellow]Computing EHR & imaging features from scratch...[/yellow]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading data...", total=None)

        train_df, valid_df, test_df = load_csv_data(config.paths)
        ehr_data = load_ehr_data(config.paths.ehr_pickle)

        image_embeddings = None
        if config.image_embedding.use_image_embeddings:
            image_embeddings = load_image_embeddings(config.paths.image_features_pickle)
            console.print(
                f"[cyan]Loaded {len(image_embeddings)} image embeddings[/cyan]"
            )

        progress.update(task, description="Data loaded")

    train_base = aggregate_by_admission(train_df)
    valid_base = aggregate_by_admission(valid_df)
    test_base = aggregate_by_admission(test_df)

    console.print("[cyan]Engineering EHR features...[/cyan]")
    train_ids = train_base[ID_COLUMN].tolist()
    valid_ids = valid_base[ID_COLUMN].tolist()
    test_ids = test_base[ID_COLUMN].tolist()

    train_ehr = engineer_ehr_features(ehr_data, train_ids)
    valid_ehr = engineer_ehr_features(ehr_data, valid_ids)
    test_ehr = engineer_ehr_features(ehr_data, test_ids)

    console.print("[cyan]Engineering imaging metadata features...[/cyan]")
    train_img = engineer_imaging_features(train_df)
    valid_img = engineer_imaging_features(valid_df)
    test_img = engineer_imaging_features(test_df)

    img_emb_svd = None
    if config.image_embedding.use_image_embeddings and image_embeddings is not None:
        console.print("[cyan]Engineering image embedding features...[/cyan]")

        train_img_emb, img_emb_svd = engineer_image_embedding_features(
            train_df,
            image_embeddings,
            config.image_embedding,
            svd=None,
            fit=True,
            cache_dir=cache_dir,
        )

        valid_img_emb, _ = engineer_image_embedding_features(
            valid_df,
            image_embeddings,
            config.image_embedding,
            svd=img_emb_svd,
            fit=False,
        )

        test_img_emb, _ = engineer_image_embedding_features(
            test_df,
            image_embeddings,
            config.image_embedding,
            svd=img_emb_svd,
            fit=False,
        )

        train_img = train_img.merge(train_img_emb, on=ID_COLUMN, how="left")
        valid_img = valid_img.merge(valid_img_emb, on=ID_COLUMN, how="left")
        test_img = test_img.merge(test_img_emb, on=ID_COLUMN, how="left")

    console.print("[cyan]Merging EHR & imaging features...[/cyan]")
    train_features = train_base.merge(train_ehr, on=ID_COLUMN, how="left")
    train_features = train_features.merge(train_img, on=ID_COLUMN, how="left")

    valid_features = valid_base.merge(valid_ehr, on=ID_COLUMN, how="left")
    valid_features = valid_features.merge(valid_img, on=ID_COLUMN, how="left")

    test_features = test_base.merge(test_ehr, on=ID_COLUMN, how="left")
    test_features = test_features.merge(test_img, on=ID_COLUMN, how="left")

    train_features.to_parquet(train_cache)
    valid_features.to_parquet(valid_cache)
    test_features.to_parquet(test_cache)

    console.print("[green]EHR & imaging features cached successfully![/green]")

    return train_features, valid_features, test_features


def load_or_compute_notes_features(
    config: PipelineConfig,
    train_ids: list,
    valid_ids: list,
    test_ids: list,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache_dir = config.paths.cache_dir
    train_cache = cache_dir / "train_notes_features.parquet"
    valid_cache = cache_dir / "valid_notes_features.parquet"
    test_cache = cache_dir / "test_notes_features.parquet"
    tfidf_cache = cache_dir / "tfidf_svd.pkl"

    if (
        not force_recompute
        and train_cache.exists()
        and valid_cache.exists()
        and test_cache.exists()
    ):
        console.print("[green]Loading cached notes features...[/green]")
        return (
            pd.read_parquet(train_cache),
            pd.read_parquet(valid_cache),
            pd.read_parquet(test_cache),
        )

    console.print("[yellow]Computing notes features from scratch...[/yellow]")

    notes_df = load_notes(config.paths.notes_csv)

    console.print("[cyan]Engineering notes features...[/cyan]")
    train_notes_subset = notes_df[notes_df[ID_COLUMN].isin(train_ids)]
    valid_notes_subset = notes_df[notes_df[ID_COLUMN].isin(valid_ids)]
    test_notes_subset = notes_df[notes_df[ID_COLUMN].isin(test_ids)]

    train_notes_feat, tfidf, svd = engineer_notes_features(
        train_notes_subset, config=config.tfidf, fit=True
    )
    valid_notes_feat, _, _ = engineer_notes_features(
        valid_notes_subset, tfidf=tfidf, svd=svd, fit=False
    )
    test_notes_feat, _, _ = engineer_notes_features(
        test_notes_subset, tfidf=tfidf, svd=svd, fit=False
    )

    with open(tfidf_cache, "wb") as f:
        pickle.dump({"tfidf": tfidf, "svd": svd}, f)

    train_notes_feat.to_parquet(train_cache)
    valid_notes_feat.to_parquet(valid_cache)
    test_notes_feat.to_parquet(test_cache)

    console.print("[green]Notes features cached successfully![/green]")

    return train_notes_feat, valid_notes_feat, test_notes_feat


def load_or_compute_features(
    config: PipelineConfig, force_recompute: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_ehr_img, valid_ehr_img, test_ehr_img = load_or_compute_ehr_imaging_features(
        config, force_recompute
    )

    train_ids = train_ehr_img[ID_COLUMN].tolist()
    valid_ids = valid_ehr_img[ID_COLUMN].tolist()
    test_ids = test_ehr_img[ID_COLUMN].tolist()

    train_notes, valid_notes, test_notes = load_or_compute_notes_features(
        config, train_ids, valid_ids, test_ids, force_recompute
    )

    console.print("[cyan]Merging all features...[/cyan]")
    train_features = train_ehr_img.merge(train_notes, on=ID_COLUMN, how="left")
    valid_features = valid_ehr_img.merge(valid_notes, on=ID_COLUMN, how="left")
    test_features = test_ehr_img.merge(test_notes, on=ID_COLUMN, how="left")

    return train_features, valid_features, test_features


def sanitize_feature_names(df: pd.DataFrame) -> pd.DataFrame:
    import re

    new_columns = {}
    for col in df.columns:
        new_col = re.sub(r'[\[\]{}",:]', "_", col)
        new_col = re.sub(r"_+", "_", new_col)
        new_col = new_col.strip("_")
        new_columns[col] = new_col
    return df.rename(columns=new_columns)


def prepare_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    y = df[TARGET_COLUMN].astype(int).values
    groups = df[GROUP_COLUMN].values

    exclude_cols = [
        ID_COLUMN,
        GROUP_COLUMN,
        "hadm_id",
        "dicom_id",
        "study_id",
        "image_path",
        "ViewPosition",
        TARGET_COLUMN,
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].copy()

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = X[numeric_cols]

    X = X.fillna(0)
    X = sanitize_feature_names(X)

    return X, y, groups


def evaluate_cv_models_on_test(
    cv_models: list,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[list[float], float, float]:
    test_scores = []
    for model in cv_models:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, y_pred_proba)
        test_scores.append(test_auc)

    return test_scores, np.mean(test_scores), np.std(test_scores)


def run_pipeline(config: PipelineConfig, force_recompute: bool = False) -> dict:
    console.print(Panel("MIMIC-IV Readmission Prediction Pipeline", style="bold blue"))

    train_features, valid_features, test_features = load_or_compute_features(
        config, force_recompute
    )

    console.print(
        f"[cyan]Train: {len(train_features)}, Valid (held-out): {len(valid_features)}, Test: {len(test_features)}[/cyan]"
    )

    X_train, y_train, groups_train = prepare_data(train_features)
    feature_names = X_train.columns.tolist()

    console.print(f"[cyan]Total features before selection: {len(feature_names)}[/cyan]")
    print_feature_list(feature_names, "Features Before Selection")

    console.print(Panel("Feature Selection (on training data only)", style="yellow"))
    X_train_selected, selection_info = select_features(
        X_train, y_train, groups_train, config.feature_selection
    )
    selected_feature_names = X_train_selected.columns.tolist()

    console.print(
        f"[green]Features after selection: {len(selected_feature_names)}[/green]"
    )
    print_feature_list(selected_feature_names, "Selected Features (Final)")

    console.print(
        Panel("Hyperparameter Optimization (on training data only)", style="yellow")
    )
    best_params, study = optimize_hyperparameters(
        X_train_selected,
        y_train,
        groups_train,
        config.lightgbm,
        config.optuna,
        db_path=str(config.paths.optuna_db),
    )

    console.print(f"[green]Best parameters: {best_params}[/green]")

    console.print(Panel("Cross-Validation (on training data)", style="yellow"))
    cv_scores, cv_models, oof_predictions = cross_validate_model(
        X_train_selected,
        y_train,
        groups_train,
        config.lightgbm,
        best_params,
        config.optuna.n_cv_folds,
    )

    console.print(
        f"[green]CV AUC: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}[/green]"
    )

    console.print(Panel("Training Final Model (on full training data)", style="yellow"))
    final_model = train_final_model(
        X_train_selected, y_train, config.lightgbm, best_params
    )

    console.print(Panel("Evaluation on Held-Out Validation Set", style="yellow"))
    valid_features_sanitized = sanitize_feature_names(valid_features)
    X_valid = valid_features_sanitized[selected_feature_names].fillna(0)
    y_valid = valid_features[TARGET_COLUMN].astype(int).values
    valid_predictions = final_model.predict_proba(X_valid)[:, 1]
    valid_auc = roc_auc_score(y_valid, valid_predictions)

    console.print(f"[bold green]Held-out Validation AUC: {valid_auc:.4f}[/bold green]")

    console.print(
        Panel("Evaluation of CV Models on Held-Out Validation Set", style="yellow")
    )
    test_scores, test_mean, test_std = evaluate_cv_models_on_test(
        cv_models, X_valid, y_valid
    )
    console.print(
        f"[bold green]Held-out Test AUC (5 CV models): {test_mean:.4f} ± {test_std:.4f}[/bold green]"
    )

    report = generate_evaluation_report(
        y_valid,
        valid_predictions,
        cv_scores,
        final_model,
        X_valid,
        selected_feature_names,
        config.paths.output_dir,
    )
    report["held_out_valid_auc"] = valid_auc
    report["test_cv_scores"] = test_scores
    report["test_cv_mean_auc"] = test_mean
    report["test_cv_std_auc"] = test_std

    console.print(
        Panel("Training Final Model on All Data (train + valid)", style="yellow")
    )
    combined_features = pd.concat([train_features, valid_features], ignore_index=True)
    combined_features_sanitized = sanitize_feature_names(combined_features)
    X_all = combined_features_sanitized[selected_feature_names].fillna(0)
    y_all = combined_features[TARGET_COLUMN].astype(int).values
    final_model_all_data = train_final_model(X_all, y_all, config.lightgbm, best_params)

    console.print(Panel("Generating Test Predictions", style="yellow"))
    test_features_sanitized = sanitize_feature_names(test_features)
    test_X = test_features_sanitized[selected_feature_names].fillna(0)
    test_predictions = final_model_all_data.predict_proba(test_X)[:, 1]

    submission = pd.DataFrame(
        {
            ID_COLUMN: test_features[ID_COLUMN],
            "prediction": test_predictions,
        }
    )
    submission.to_csv(config.paths.output_dir / "submission.csv", index=False)

    console.print(
        Panel(
            f"Pipeline Complete!\n"
            f"CV AUC (train): {report['cv_mean_auc']:.4f} ± {report['cv_std_auc']:.4f}\n"
            f"Held-out Test AUC (5 CV models): {test_mean:.4f} ± {test_std:.4f}\n"
            f"Held-out Validation AUC (final model): {valid_auc:.4f}",
            style="bold green",
        )
    )

    return {
        "report": report,
        "best_params": best_params,
        "selection_info": selection_info,
        "final_model": final_model,
        "feature_names": selected_feature_names,
    }


def main():
    np.random.seed(RANDOM_SEED)

    config = PipelineConfig()
    results = run_pipeline(config, force_recompute=False)

    return results


if __name__ == "__main__":
    main()
