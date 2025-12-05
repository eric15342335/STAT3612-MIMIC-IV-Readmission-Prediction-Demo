from dataclasses import dataclass, field
from pathlib import Path

RANDOM_SEED = 42
TARGET_COLUMN = "readmitted_within_30days"
GROUP_COLUMN = "subject_id"
ID_COLUMN = "id"


@dataclass
class PathConfig:
    root: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    train_csv: Path = field(init=False)
    valid_csv: Path = field(init=False)
    test_csv: Path = field(init=False)
    notes_csv: Path = field(init=False)
    ehr_pickle: Path = field(init=False)
    image_features_pickle: Path = field(init=False)
    cache_dir: Path = field(init=False)
    output_dir: Path = field(init=False)
    optuna_db: Path = field(init=False)

    def __post_init__(self):
        self.train_csv = self.root / "train.csv"
        self.valid_csv = self.root / "valid.csv"
        self.test_csv = self.root / "test.csv"
        self.notes_csv = self.root / "notes.csv"
        self.ehr_pickle = self.root / "ehr_preprocessed_seq_by_day_cat_embedding.pkl"
        self.image_features_pickle = self.root / "image_features.pkl"
        self.cache_dir = self.root / "cache"
        self.output_dir = self.root / "output"
        self.optuna_db = self.root / "optuna_study.db"

        self.cache_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)


@dataclass
class TFIDFConfig:
    ngram_range: tuple[int, int] = (1, 2)
    max_df: float = 0.96
    min_df: int = 2
    sublinear_tf: bool = True
    svd_components: int = 200
    use_svd: bool = True
    max_features: int | None = None


@dataclass
class ImageEmbeddingConfig:
    use_image_embeddings: bool = True
    use_svd: bool = True
    svd_components: int = 100


@dataclass
class FeatureSelectionConfig:
    variance_threshold: float = 0.0
    spearman_threshold: float = 1.0
    use_permutation_importance: bool = False
    lgbm_n_estimators: int = 200
    lgbm_subsample: float = 0.9
    lgbm_colsample_bytree: float = 0.5


@dataclass
class LightGBMConfig:
    n_estimators: int = 300
    max_depth: int = 5
    subsample: float = 0.9
    subsample_freq: int = 1
    colsample_bytree: float = 0.5
    is_unbalance: bool = True
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    min_child_samples: int = 1
    random_state: int = RANDOM_SEED


@dataclass
class OptunaConfig:
    n_trials: int = 20
    n_cv_folds: int = 5
    study_name: str = "mimic_iv_readmission"


@dataclass
class PipelineConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    tfidf: TFIDFConfig = field(default_factory=TFIDFConfig)
    image_embedding: ImageEmbeddingConfig = field(default_factory=ImageEmbeddingConfig)
    feature_selection: FeatureSelectionConfig = field(
        default_factory=FeatureSelectionConfig
    )
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    optuna: OptunaConfig = field(default_factory=OptunaConfig)
