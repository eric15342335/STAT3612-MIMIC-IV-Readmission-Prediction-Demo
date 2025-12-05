import re
from typing import Optional, Union

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from src.config import TFIDFConfig

console = Console()


def preprocess_text(text: str) -> str:
    # Remove MIMIC de-identification markers
    text = re.sub(r"\[\*\*[^\]]*\*\*\]", " ", text)

    # Remove non-clinical identifiers only
    text = re.sub(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", " DATE ", text)  # Dates → token
    text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?(\s*[ap]m)?", " TIME ", text)  # Times → token

    # Normalize measurements (preserve, don't delete)
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*(mg|ml|mcg|kg|cm|mm|l|dl|g|%|units?)", r"\1\2", text
    )  # "5 mg" → "5mg"

    # Keep clinical numbers, normalize excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def count_words(text: str) -> int:
    return len(text.split())


def count_characters(text: str) -> int:
    return len(text)


def count_punctuations(text: str) -> int:
    text_no_placeholder = text.replace("___", "")
    return sum(1 for char in text_no_placeholder if char in ".,;:!?-()[]{}\"'")


def count_numerics(text: str) -> int:
    return sum(1 for char in text if char.isdigit())


def count_words_by_length(text: str) -> dict[str, int]:
    words = text.split()
    counts = {f"words_len_{i}": 0 for i in range(1, 5)}
    counts["words_len_5plus"] = 0

    for word in words:
        length = len(word)
        if length < 5:
            counts[f"words_len_{length}"] += 1
        else:
            counts["words_len_5plus"] += 1

    return counts


def compute_generic_text_features(text: str) -> dict[str, float]:
    features = {
        "note_word_count": count_words(text),
        "note_char_count": count_characters(text),
        "note_punct_count": count_punctuations(text),
        "note_numeric_count": count_numerics(text),
    }
    features.update({f"note_{k}": v for k, v in count_words_by_length(text).items()})
    return features


def compute_prior_visits(notes_df: pd.DataFrame) -> pd.DataFrame:
    subject_notes = (
        notes_df.groupby("subject_id")["note_seq"]
        .apply(lambda x: sorted(x.unique()))
        .to_dict()
    )

    prior_visits = []
    for _, row in notes_df.iterrows():
        subject_id = row["subject_id"]
        note_seq = row["note_seq"]
        all_seqs = subject_notes[subject_id]
        prior_count = sum(1 for seq in all_seqs if seq < note_seq)
        prior_visits.append({"id": row["id"], "note_prior_visits": prior_count})

    return pd.DataFrame(prior_visits)


def compute_deceased_patient(notes_df: pd.DataFrame) -> pd.DataFrame:
    deceased_ids = set(
        notes_df[
            notes_df["text"].str.contains(
                r"Discharge\s+\w+:\s*\n\s*(?:Deceased|Expired)", case=False, regex=True
            )
        ]["id"].unique()
    )

    unique_ids = notes_df["id"].unique()
    deceased_df = pd.DataFrame(
        {
            "id": unique_ids,
            "deceased_patient": [1 if uid in deceased_ids else 0 for uid in unique_ids],
        }
    )
    return deceased_df


def find_optimal_components(
    explained_variance_ratio: np.ndarray,
    min_variance: float = 0.80,
    diminishing_threshold: float = 0.001,
) -> int:
    cumulative = np.cumsum(explained_variance_ratio)

    for i in range(1, len(cumulative)):
        gain = cumulative[i] - cumulative[i - 1]
        if cumulative[i] >= min_variance and gain < diminishing_threshold:
            return i + 1

    return len(cumulative)


def display_variance_table(
    explained_variance_ratio: np.ndarray, optimal_components: int
) -> None:
    cumulative = np.cumsum(explained_variance_ratio)

    table = Table(title="TF-IDF SVD Cumulative Explained Variance")
    table.add_column("Components", justify="right", style="cyan")
    table.add_column("Cumulative Variance", justify="right", style="green")
    table.add_column("Marginal Gain", justify="right", style="yellow")
    table.add_column("", justify="center")

    display_points = [1, 5, 10, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500]
    display_points = [p for p in display_points if p <= len(cumulative)]

    if optimal_components not in display_points:
        display_points.append(optimal_components)
        display_points.sort()

    for i, n in enumerate(display_points):
        idx = n - 1
        cum_var = cumulative[idx]
        gain = cum_var if n == 1 else cumulative[idx] - cumulative[idx - 1]
        marker = "◀ optimal" if n == optimal_components else ""

        style = "bold green" if n == optimal_components else None
        table.add_row(str(n), f"{cum_var:.4f}", f"{gain:.6f}", marker, style=style)

    console.print(table)
    console.print(
        f"\n[bold]Selected [cyan]{optimal_components}[/cyan] components "
        f"explaining [green]{cumulative[optimal_components - 1]:.2%}[/green] of variance[/bold]\n"
    )


def fit_tfidf_svd(
    texts: list[str], config: TFIDFConfig
) -> tuple[TfidfVectorizer, Optional[TruncatedSVD], Optional[int]]:
    preprocessed_texts = [preprocess_text(t) for t in texts]

    max_features = None if config.use_svd else config.max_features

    tfidf = TfidfVectorizer(
        ngram_range=config.ngram_range,
        max_df=config.max_df,
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
        max_features=max_features,
        strip_accents="unicode",
        lowercase=True,
        stop_words=None,
    )
    tfidf_matrix = tfidf.fit_transform(preprocessed_texts)

    if not config.use_svd:
        console.print(
            f"[bold]SVD disabled. Using raw TF-IDF features "
            f"([cyan]{tfidf_matrix.shape[1]}[/cyan] dimensions)[/bold]\n"
        )
        return tfidf, None, None

    max_components = min(config.svd_components, tfidf_matrix.shape[1] - 1)
    svd_full = TruncatedSVD(n_components=max_components, random_state=42)
    svd_full.fit(tfidf_matrix)

    optimal_components = find_optimal_components(svd_full.explained_variance_ratio_)
    display_variance_table(svd_full.explained_variance_ratio_, optimal_components)

    svd = TruncatedSVD(n_components=optimal_components, random_state=42)
    svd.fit(tfidf_matrix)

    return tfidf, svd, optimal_components


def transform_tfidf(
    texts: list[str], tfidf: TfidfVectorizer, svd: Optional[TruncatedSVD] = None
) -> Union[np.ndarray, csr_matrix]:
    preprocessed_texts = [preprocess_text(t) for t in texts]
    tfidf_matrix = tfidf.transform(preprocessed_texts)
    if svd is not None:
        return svd.transform(tfidf_matrix)
    return tfidf_matrix


def engineer_notes_features(
    notes_df: pd.DataFrame,
    tfidf: Optional[TfidfVectorizer] = None,
    svd: Optional[TruncatedSVD] = None,
    config: Optional[TFIDFConfig] = None,
    fit: bool = False,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, Optional[TfidfVectorizer], Optional[TruncatedSVD]]:
    unique_notes = notes_df.drop_duplicates(subset=["id"])

    generic_features = []
    iterator = tqdm(
        unique_notes.iterrows(),
        total=len(unique_notes),
        desc="Notes Features",
        disable=not show_progress,
    )

    for _, row in iterator:
        features = {"id": row["id"]}
        features.update(compute_generic_text_features(row["text"]))
        generic_features.append(features)

    generic_df = pd.DataFrame(generic_features)

    prior_visits_df = compute_prior_visits(notes_df)
    prior_visits_df = prior_visits_df.drop_duplicates(subset=["id"])

    deceased_df = compute_deceased_patient(notes_df)
    deceased_df = deceased_df.drop_duplicates(subset=["id"])

    texts = unique_notes["text"].tolist()
    ids = unique_notes["id"].tolist()

    if fit:
        if config is None:
            config = TFIDFConfig()
        tfidf, svd, _ = fit_tfidf_svd(texts, config)

    if tfidf is not None:
        tfidf_features = transform_tfidf(texts, tfidf, svd)
        if isinstance(tfidf_features, csr_matrix):
            tfidf_features = tfidf_features.toarray()
        if svd is not None:
            columns = [f"tfidf_svd_{i}" for i in range(tfidf_features.shape[1])]
        else:
            columns = [f"tfidf_{name}" for name in tfidf.get_feature_names_out()]
        tfidf_df = pd.DataFrame(tfidf_features, columns=columns)
        tfidf_df["id"] = ids
    else:
        tfidf_df = pd.DataFrame({"id": ids})

    result = generic_df.merge(prior_visits_df, on="id", how="left")
    result = result.merge(deceased_df, on="id", how="left")
    result = result.merge(tfidf_df, on="id", how="left")

    return result, tfidf, svd
