"""
Mushroom Classification System — Main Pipeline
Runs all steps end-to-end:
  1. Data Understanding
  2. Preprocessing
  3. Model Building
  4. Evaluation
  5. Feature Importance
  6. Optimization
  7. Save Model
  8. Explainability
"""

import os
import warnings
warnings.filterwarnings("ignore")

from src.data_loader       import load_data, analyze_data, preprocess_data
from src.models            import split_data, train_all_models
from src.feature_importance import plot_feature_importance
from src.optimization      import tune_random_forest
from src.save_model        import save_model
from src.explainability    import explain_with_shap


def main():
    print("\n" + "#"*60)
    print("#   MUSHROOM CLASSIFICATION SYSTEM — FULL PIPELINE       #")
    print("#"*60)

    # ── Step 1: Load & Understand ──────────────────────────────────
    df = load_data()
    analyze_data(df)

    # ── Step 2: Preprocess ─────────────────────────────────────────
    X, y, encoders = preprocess_data(df)

    # ── Step 3 & 4: Train & Evaluate all models ────────────────────
    X_train, X_test, y_train, y_test = split_data(X, y)
    results_df, trained_models, best_name = train_all_models(
        X_train, X_test, y_train, y_test
    )

    # ── Step 5: Feature Importance (Random Forest) ─────────────────
    rf_model = trained_models["Random Forest"]
    plot_feature_importance(rf_model, list(X.columns), model_name="Random Forest")

    # ── Step 6: Hyperparameter Tuning ──────────────────────────────
    tuned_model, best_params = tune_random_forest(
        X_train, X_test, y_train, y_test
    )

    # ── Step 7: Save best model ────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 7: SAVING MODEL")
    print("="*60)
    save_model(tuned_model, encoders, list(X.columns))

    # ── Step 8: Explainability ─────────────────────────────────────
    explain_with_shap(tuned_model, X_train, X_test, list(X.columns))

    # ── Done ───────────────────────────────────────────────────────
    print("\n" + "#"*60)
    print("PIPELINE COMPLETE")
    print(f"Best model : Random Forest (tuned)")
    print(f"Outputs    : ./outputs/")
    print(f"Model file : ./models/best_model.joblib")
    print(f"API        : run  python app/api.py  to start Flask server")
    print("#"*60 + "\n")


if __name__ == "__main__":
    main()
