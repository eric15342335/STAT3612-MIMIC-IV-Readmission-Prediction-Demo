# STAT3612 MIMIC-IV Readmission Prediction Demo

This is an example machine learning pipeline demonstrating how you can use the MIMIC-IV dataset to predict patient readmissions using LightGBM.

The pipeline includes data preprocessing, feature engineering, model training with hyperparameter tuning using Optuna, and evaluation.

The codebase does *not* include our submitted models and code for the competition due to maintainability reasons. However, we believe the provided code should be sufficient for you to understand the overall approach and replicate the results similarly.

![AUROC Curve](./output/roc_curve.png)

![AUPRC Curve](./output/pr_curve.png)

![Feature Importance](./output/feature_importance.png)

![SHAP Summary Plot](./output/shap_summary.png)

The codebase follows a modular design, and is largely engineered by Claude Opus 4.5 (Agent mode, GitHub Copilot). [Design documentation](DESIGN.DOCS.md) provides more details on the prompt.

Dataset are not included in the repository.

If you have any questions, feel free to open an issue or contact the authors.
