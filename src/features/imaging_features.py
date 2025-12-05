import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.decomposition import TruncatedSVD
from tqdm.auto import tqdm

from src.config import ImageEmbeddingConfig

console = Console()


def engineer_imaging_features(df: pd.DataFrame) -> pd.DataFrame:
    view_position_col = "ViewPosition"
    id_col = "id"

    img_features = df.groupby(id_col).agg(
        img_count_ap=(view_position_col, lambda x: (x == "AP").sum()),
        img_count_pa=(view_position_col, lambda x: (x == "PA").sum()),
        img_count_total=(view_position_col, "count"),
    )

    img_features = img_features.reset_index()
    img_features["img_ap_ratio"] = img_features["img_count_ap"] / img_features[
        "img_count_total"
    ].replace(0, 1)
    img_features["img_pa_ratio"] = img_features["img_count_pa"] / img_features[
        "img_count_total"
    ].replace(0, 1)

    return img_features


def load_image_embeddings(path: Path) -> dict:
    return pd.read_pickle(path)


def display_image_embedding_variance_table(
    explained_variance_ratio: np.ndarray,
    explained_variance: np.ndarray,
    n_components: int,
) -> None:
    cumulative = np.cumsum(explained_variance_ratio)

    table = Table(title="Image Embedding SVD Cumulative Explained Variance")
    table.add_column("Components", justify="right", style="cyan")
    table.add_column("Cumulative Variance", justify="right", style="green")
    table.add_column("Marginal Gain", justify="right", style="yellow")
    table.add_column("Explained Variance", justify="right", style="magenta")

    display_points = [1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500]
    display_points = [p for p in display_points if p <= len(cumulative)]

    if n_components not in display_points and n_components <= len(cumulative):
        display_points.append(n_components)
        display_points.sort()

    for n in display_points:
        idx = n - 1
        cum_var = cumulative[idx]
        gain = cum_var if n == 1 else cumulative[idx] - cumulative[idx - 1]
        exp_var = explained_variance[idx]

        style = "bold green" if n == n_components else None
        table.add_row(
            str(n), f"{cum_var:.4f}", f"{gain:.6f}", f"{exp_var:.4f}", style=style
        )

    console.print(table)
    console.print(
        f"\n[bold]Selected [cyan]{n_components}[/cyan] components "
        f"explaining [green]{cumulative[n_components - 1]:.2%}[/green] of variance[/bold]\n"
    )


def fit_image_embedding_svd(
    embeddings_matrix: np.ndarray, config: ImageEmbeddingConfig
) -> TruncatedSVD:
    max_components = min(config.svd_components, embeddings_matrix.shape[1] - 1)
    svd = TruncatedSVD(n_components=max_components, random_state=42)
    svd.fit(embeddings_matrix)

    display_image_embedding_variance_table(
        svd.explained_variance_ratio_,
        svd.explained_variance_,
        max_components,
    )

    return svd


def engineer_image_embedding_features(
    df: pd.DataFrame,
    image_embeddings: dict,
    config: ImageEmbeddingConfig,
    svd: Optional[TruncatedSVD] = None,
    fit: bool = False,
    cache_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, Optional[TruncatedSVD]]:
    if not config.use_image_embeddings:
        unique_ids = df["id"].unique()
        return pd.DataFrame({"id": unique_ids}), None

    id_col = "id"
    image_path_col = "image_path"

    id_to_images = df.groupby(id_col)[image_path_col].apply(list).to_dict()
    unique_ids = list(id_to_images.keys())

    if fit and config.use_svd:
        console.print("[cyan]Collecting training image embeddings for SVD...[/cyan]")
        all_train_embeddings = []
        for img_list in tqdm(id_to_images.values(), desc="Collecting embeddings"):
            for img_path in img_list:
                if img_path in image_embeddings:
                    all_train_embeddings.append(image_embeddings[img_path])

        if all_train_embeddings:
            embeddings_matrix = np.vstack(all_train_embeddings)
            console.print(
                f"[cyan]Fitting SVD on {len(all_train_embeddings)} image embeddings "
                f"(shape: {embeddings_matrix.shape})...[/cyan]"
            )
            svd = fit_image_embedding_svd(embeddings_matrix, config)

            if cache_dir is not None:
                svd_cache_path = cache_dir / "image_embedding_svd.pkl"
                with open(svd_cache_path, "wb") as f:
                    pickle.dump(svd, f)
                console.print(
                    f"[green]Image embedding SVD cached to {svd_cache_path}[/green]"
                )

    console.print("[cyan]Computing mean-pooled image embedding features...[/cyan]")
    features_list = []

    for admission_id in tqdm(unique_ids, desc="Image Embeddings"):
        img_paths = id_to_images[admission_id]
        embeddings = []

        for img_path in img_paths:
            if img_path in image_embeddings:
                embeddings.append(image_embeddings[img_path])

        if embeddings:
            stacked = np.vstack(embeddings)

            if config.use_svd and svd is not None:
                transformed = svd.transform(stacked)
                mean_embedding = np.mean(transformed, axis=0)
                feature_names = [
                    f"img_emb_svd_{i}" for i in range(mean_embedding.shape[0])
                ]
            else:
                mean_embedding = np.mean(stacked, axis=0)
                feature_names = [f"img_emb_{i}" for i in range(mean_embedding.shape[0])]

            feature_dict = {"id": admission_id}
            feature_dict.update(dict(zip(feature_names, mean_embedding)))
            features_list.append(feature_dict)
        else:
            feature_dict = {"id": admission_id}
            if config.use_svd and svd is not None:
                n_features = svd.n_components
                feature_names = [f"img_emb_svd_{i}" for i in range(n_features)]
            else:
                n_features = 1024
                feature_names = [f"img_emb_{i}" for i in range(n_features)]
            feature_dict.update({name: np.nan for name in feature_names})
            features_list.append(feature_dict)

    features_df = pd.DataFrame(features_list)
    return features_df, svd
