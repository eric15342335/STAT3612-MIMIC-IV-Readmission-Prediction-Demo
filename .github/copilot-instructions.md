# Copilot Instructions for MIMIC-IV Readmission Prediction

## Project Overview
Binary classification pipeline predicting 30-day hospital readmission using MIMIC-IV electronic health records, imaging metadata, and clinical notes. Target column: `readmitted_within_30days`.

## Data Structure
- **train.csv / valid.csv / test.csv**: Main datasets with `id`, `subject_id`, `hadm_id`, `ViewPosition`, `image_path`
- **notes.csv**: Clinical notes with `text` and `note_seq` (for deriving prior visit count)
- **EHR data**: Loaded from pickle file (separate from CSVs)
- Group identifier for CV: `subject_id` (same patient cannot appear in train and validation)

## ML Pipeline Architecture

### Feature Engineering (cache to parquet)
1. **EHR features**: Temporal (.diff, .pct_change, .rolling), statistical (.mean, .std, .skew, .kurtosis), quantile (.quantile(0.25/0.5/0.75))
2. **Imaging metadata**: Count AP/PA/total images per admission (ignore actual images)
3. **Clinical notes**: Word/char counts, TF-IDF with TruncatedSVD(n_components=500), prior visit count from `note_seq`

### Feature Selection Pipeline
```python
VarianceThreshold()  # Remove zero-variance
spearmanr(threshold=0.99)  # Remove high correlation
PermutationImportance(LightGBM(n_estimators=200, subsample=0.5, colsample_bytree=0.5))  # Remove importance <= 0
```

### Model Training
- **CV**: `StratifiedGroupKFold(n_splits=5)` with `groups=subject_id`
- **Model**: LightGBM with `is_unbalance=True`, `max_depth=5`, `random_state=42`
- **Tuning**: Optuna (50 trials), `TPESampler(multivariate=True)`, `WilcoxonPruner` for fold pruning
- **Metric**: ROC-AUC

## Code Conventions
- Use `uv add` or `uv pip install` for dependencies (virtual env at `.venv`)
- Random seed: 42 for all operations
- Progress bars: `tqdm` with `rich`
- Dashboards: Streamlit for visualization
- Run formatters after edits: `ruff check` → `black` → `isort` → `ruff format`

## Key Dependencies
LightGBM, scikit-learn, Optuna (with optuna-dashboard), pandas, SHAP for interpretability

## Common Patterns
- Always use `StratifiedGroupKFold` to prevent data leakage across patient admissions
- Cache engineered features as parquet before model training
- Use SHAP values for model interpretability post-training
