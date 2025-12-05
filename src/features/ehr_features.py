import re

import numpy as np
import pandas as pd
from rich.console import Console
from scipy.stats import skew
from tqdm.auto import tqdm

console = Console()


def detect_static_columns(
    feat_dict: dict, feature_cols: list[str], variance_threshold: float = 1e-10
) -> set[str]:
    static_cols = set(feature_cols)

    for adm_id, arr in feat_dict.items():
        if arr.shape[0] < 2:
            continue

        for col_idx, col_name in enumerate(feature_cols):
            if col_name not in static_cols:
                continue

            col_data = arr[:, col_idx]
            col_clean = col_data[~np.isnan(col_data)]

            if len(col_clean) < 2:
                continue

            variance = np.var(col_clean)
            if variance > variance_threshold:
                static_cols.discard(col_name)

        if not static_cols:
            break

    return static_cols


def compute_temporal_features_per_column(
    arr: np.ndarray, feature_cols: list[str], skip_cols: set[str] | None = None
) -> dict[str, float]:
    features = {}
    n_rows, n_cols = arr.shape
    skip_cols = skip_cols or set()

    for col_idx, col_name in enumerate(feature_cols):
        if col_name in skip_cols:
            continue

        col_data = arr[:, col_idx]

        if n_rows < 2:
            features[f"{col_name}_diff_abs_mean"] = 0.0
            features[f"{col_name}_diff_abs_std"] = 0.0
            # features[f"{col_name}_pct_change_mean"] = 0.0
            # features[f"{col_name}_pct_change_std"] = 0.0
            features[f"{col_name}_rolling3_mean"] = float(np.nanmean(col_data))
            features[f"{col_name}_rolling3_std"] = 0.0
            continue

        diff = np.diff(col_data)
        diff_abs = np.abs(diff)

        # with np.errstate(divide="ignore", invalid="ignore"):
        #     pct_change = np.where(col_data[:-1] != 0, diff / col_data[:-1], 0)

        if n_rows >= 3:
            rolling_means = np.array(
                [np.nanmean(col_data[i : i + 3]) for i in range(n_rows - 2)]
            )
            rolling_stds = np.array(
                [np.nanstd(col_data[i : i + 3]) for i in range(n_rows - 2)]
            )
        else:
            rolling_means = col_data
            rolling_stds = np.zeros_like(col_data)

        features[f"{col_name}_diff_abs_mean"] = float(np.nanmean(diff_abs))
        features[f"{col_name}_diff_abs_std"] = float(np.nanstd(diff_abs))
        # features[f"{col_name}_pct_change_mean"] = float(np.nanmean(pct_change))
        # features[f"{col_name}_pct_change_std"] = float(np.nanstd(pct_change))
        features[f"{col_name}_rolling3_mean"] = float(np.nanmean(rolling_means))
        features[f"{col_name}_rolling3_std"] = float(np.nanmean(rolling_stds))

    return features


def compute_statistical_features_per_column(
    arr: np.ndarray, feature_cols: list[str], skip_cols: set[str] | None = None
) -> dict[str, float]:
    features = {}
    skip_cols = skip_cols or set()

    for col_idx, col_name in enumerate(feature_cols):
        if col_name in skip_cols:
            features[f"{col_name}_value"] = float(arr[0, col_idx])
            continue

        col_data = arr[:, col_idx]
        col_clean = col_data[~np.isnan(col_data)]

        if len(col_clean) == 0:
            features[f"{col_name}_mean"] = 0.0
            features[f"{col_name}_std"] = 0.0
            # features[f"{col_name}_min"] = 0.0
            # features[f"{col_name}_max"] = 0.0
            features[f"{col_name}_skew"] = 0.0
            # features[f"{col_name}_kurtosis"] = 0.0
            continue

        features[f"{col_name}_mean"] = float(np.nanmean(col_clean))
        features[f"{col_name}_std"] = float(np.nanstd(col_clean))
        # features[f"{col_name}_min"] = float(np.nanmin(col_clean))
        # features[f"{col_name}_max"] = float(np.nanmax(col_clean))

        if len(col_clean) > 2:
            features[f"{col_name}_skew"] = float(skew(col_clean, nan_policy="omit"))
            # features[f"{col_name}_kurtosis"] = float(
            #     kurtosis(col_clean, nan_policy="omit")
            # )
        else:
            features[f"{col_name}_skew"] = 0.0
            # features[f"{col_name}_kurtosis"] = 0.0

    return features


def compute_quantile_features_per_column(
    arr: np.ndarray, feature_cols: list[str], skip_cols: set[str] | None = None
) -> dict[str, float]:
    features = {}
    skip_cols = skip_cols or set()

    for col_idx, col_name in enumerate(feature_cols):
        if col_name in skip_cols:
            continue

        col_data = arr[:, col_idx]
        col_clean = col_data[~np.isnan(col_data)]

        if len(col_clean) == 0:
            features[f"{col_name}_q25"] = 0.0
            features[f"{col_name}_q50"] = 0.0
            features[f"{col_name}_q75"] = 0.0
            continue

        features[f"{col_name}_q25"] = float(np.nanpercentile(col_clean, 25))
        features[f"{col_name}_q50"] = float(np.nanpercentile(col_clean, 50))
        features[f"{col_name}_q75"] = float(np.nanpercentile(col_clean, 75))

    return features


def compute_domain_features(
    arr: np.ndarray,
    feature_cols: list[str],
    lab_cols: list[str],
    med_cols: list[str],
) -> dict[str, float]:
    col_to_idx = {col: i for i, col in enumerate(feature_cols)}

    lab_indices = [col_to_idx[col] for col in lab_cols if col in col_to_idx]
    med_indices = [col_to_idx[col] for col in med_cols if col in col_to_idx]

    icd_pattern = re.compile(r"^[A-Za-z0-9]{3}-[A-Za-z0-9]{3}$")
    icd_indices = [col_to_idx[col] for col in feature_cols if icd_pattern.match(col)]

    length_of_stay = arr.shape[0]
    lab_sum = float(np.nansum(arr[:, lab_indices])) if lab_indices else 0.0
    med_sum = float(np.nansum(arr[:, med_indices])) if med_indices else 0.0
    icd_sum = float(np.nansum(arr[:, icd_indices])) if icd_indices else 0.0

    med_row_sums = (
        np.nansum(arr[:, med_indices], axis=1)
        if med_indices
        else np.zeros(arr.shape[0])
    )
    icd_row_sums = (
        np.nansum(arr[:, icd_indices], axis=1)
        if icd_indices
        else np.zeros(arr.shape[0])
    )

    return {
        "length_of_stay": length_of_stay,
        "lab_sum": lab_sum,
        "med_sum": med_sum,
        "icd_sum": icd_sum,
        "med_row_sum_mean": float(np.nanmean(med_row_sums)),
        "med_row_sum_max": (
            float(np.nanmax(med_row_sums)) if len(med_row_sums) > 0 else 0.0
        ),
        "med_row_sum_std": float(np.nanstd(med_row_sums)),
        "icd_row_sum_mean": float(np.nanmean(icd_row_sums)),
        "icd_row_sum_max": (
            float(np.nanmax(icd_row_sums)) if len(icd_row_sums) > 0 else 0.0
        ),
        "icd_row_sum_std": float(np.nanstd(icd_row_sums)),
    }


def extract_last_row_features(
    arr: np.ndarray, feature_cols: list[str]
) -> dict[str, float]:
    last_row = arr[-1, :]
    return {f"last_{col}": float(last_row[i]) for i, col in enumerate(feature_cols)}


def engineer_ehr_features(
    ehr_data: dict, admission_ids: list[str], show_progress: bool = True
) -> pd.DataFrame:
    feat_dict = ehr_data["feat_dict"]
    feature_cols = ehr_data["feature_cols"]
    lab_cols = ehr_data["lab_cols"]
    med_cols = ehr_data["med_cols"]

    console.print("[cyan]Detecting static columns in EHR data...[/cyan]")
    static_cols = detect_static_columns(feat_dict, feature_cols)
    dynamic_cols = [col for col in feature_cols if col not in static_cols]

    console.print(
        f"[green]Static columns (no temporal features): {len(static_cols)}[/green]"
    )
    console.print(
        f"[green]Dynamic columns (full feature set): {len(dynamic_cols)}[/green]"
    )

    if static_cols:
        console.print(
            f"[dim]Static columns: {sorted(static_cols)[:10]}{'...' if len(static_cols) > 10 else ''}[/dim]"
        )

    records = []
    iterator = tqdm(admission_ids, desc="EHR Features", disable=not show_progress)

    for adm_id in iterator:
        if adm_id not in feat_dict:
            records.append({"id": adm_id})
            continue

        arr = feat_dict[adm_id]
        record = {"id": adm_id}

        temporal = compute_temporal_features_per_column(arr, feature_cols, static_cols)
        record.update(temporal)

        statistical = compute_statistical_features_per_column(
            arr, feature_cols, static_cols
        )
        record.update(statistical)

        quantile = compute_quantile_features_per_column(arr, feature_cols, static_cols)
        record.update(quantile)

        domain = compute_domain_features(arr, feature_cols, lab_cols, med_cols)
        for k, v in domain.items():
            record[f"ehr_{k}"] = v

        last_row = extract_last_row_features(arr, feature_cols)
        for k, v in last_row.items():
            record[k] = v

        records.append(record)

    return pd.DataFrame(records)
