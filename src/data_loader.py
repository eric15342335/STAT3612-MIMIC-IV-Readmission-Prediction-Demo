from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.config import PathConfig

console = Console()


def load_csv_data(paths: PathConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(paths.train_csv)
    valid_df = pd.read_csv(paths.valid_csv)
    test_df = pd.read_csv(paths.test_csv)
    return train_df, valid_df, test_df


def load_notes(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_ehr_data(path: Path, debug: bool = True) -> dict:
    data = pd.read_pickle(path)
    if debug:
        debug_ehr_data(data)
    return data


def debug_ehr_data(ehr_data: dict) -> None:
    feat_dict = ehr_data.get("feat_dict", {})
    feature_cols = ehr_data.get("feature_cols", [])
    lab_cols = ehr_data.get("lab_cols", [])
    med_cols = ehr_data.get("med_cols", [])

    console.print("\n[bold cyan]═══ EHR Data Summary ═══[/bold cyan]")

    summary_table = Table(title="EHR Data Structure", show_header=True)
    summary_table.add_column("Property", style="cyan")
    summary_table.add_column("Value", style="green")

    summary_table.add_row("Total Patients", str(len(feat_dict)))
    summary_table.add_row("Feature Columns", str(len(feature_cols)))
    summary_table.add_row("Lab Columns", str(len(lab_cols)))
    summary_table.add_row("Med Columns", str(len(med_cols)))

    console.print(summary_table)

    if feature_cols:
        console.print("\n[bold yellow]Feature Columns:[/bold yellow]")
        console.print(f"  First 10: {feature_cols[:10]}")
        if len(feature_cols) > 10:
            console.print(f"  ... and {len(feature_cols) - 10} more")

    if lab_cols:
        console.print("\n[bold yellow]Lab Columns:[/bold yellow]")
        console.print(f"  First 10: {lab_cols[:10]}")
        if len(lab_cols) > 10:
            console.print(f"  ... and {len(lab_cols) - 10} more")

    if med_cols:
        console.print("\n[bold yellow]Med Columns:[/bold yellow]")
        console.print(f"  First 10: {med_cols[:10]}")
        if len(med_cols) > 10:
            console.print(f"  ... and {len(med_cols) - 10} more")

    if feat_dict:
        sample_ids = list(feat_dict.keys())[:5]
        console.print("\n[bold magenta]Sample Patient Vitals:[/bold magenta]")

        vitals_table = Table(title="Patient Data Shapes", show_header=True)
        vitals_table.add_column("Patient ID", style="cyan")
        vitals_table.add_column("Shape (days × features)", style="green")
        vitals_table.add_column("Non-NaN %", style="yellow")
        vitals_table.add_column("Min", style="blue")
        vitals_table.add_column("Max", style="blue")
        vitals_table.add_column("Mean", style="blue")

        for pid in sample_ids:
            arr = feat_dict[pid]
            non_nan_pct = 100 * np.sum(~np.isnan(arr)) / arr.size if arr.size > 0 else 0
            arr_clean = arr[~np.isnan(arr)]
            min_val = f"{np.min(arr_clean):.2f}" if len(arr_clean) > 0 else "N/A"
            max_val = f"{np.max(arr_clean):.2f}" if len(arr_clean) > 0 else "N/A"
            mean_val = f"{np.mean(arr_clean):.2f}" if len(arr_clean) > 0 else "N/A"

            vitals_table.add_row(
                str(pid),
                str(arr.shape),
                f"{non_nan_pct:.1f}%",
                min_val,
                max_val,
                mean_val,
            )

        console.print(vitals_table)

        all_shapes = [feat_dict[k].shape for k in feat_dict]
        days = [s[0] for s in all_shapes]
        console.print("\n[bold]Length of Stay Distribution:[/bold]")
        console.print(
            f"  Min: {min(days)} days, Max: {max(days)} days, Mean: {np.mean(days):.1f} days"
        )

    console.print("[bold cyan]═══════════════════════[/bold cyan]\n")


def get_unique_admissions(df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
    return df.drop_duplicates(subset=[id_col])


def aggregate_by_admission(df: pd.DataFrame, id_col: str = "id") -> pd.DataFrame:
    return df.groupby(id_col).first().reset_index()
