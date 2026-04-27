"""
Step 6: Hyperparameter Optimization
Uses RandomizedSearchCV to tune the best model (Random Forest).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import f1_score, classification_report


def tune_random_forest(X_train, X_test, y_train, y_test):
    """
    Tune Random Forest with RandomizedSearchCV.
    Returns the best estimator.
    """
    print("\n" + "="*60)
    print("STEP 6: HYPERPARAMETER OPTIMIZATION (RandomizedSearchCV)")
    print("="*60)

    param_dist = {
        "n_estimators":      [50, 100, 200, 300],
        "max_depth":         [None, 5, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2", None],
        "bootstrap":         [True, False],
    }

    rf = RandomForestClassifier(random_state=42)
    search = RandomizedSearchCV(
        rf,
        param_distributions=param_dist,
        n_iter=30,
        cv=5,
        scoring="f1",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    print("\nRunning RandomizedSearchCV (30 iterations, 5-fold CV)...")
    search.fit(X_train, y_train)

    print(f"\nBest Parameters: {search.best_params_}")
    print(f"Best CV F1-Score: {search.best_score_:.4f}")

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    f1 = f1_score(y_test, y_pred)

    print(f"\nTuned Model Test F1-Score: {f1:.4f}")
    print("\nClassification Report (Tuned Model):")
    print(classification_report(y_test, y_pred, target_names=["edible", "poisonous"]))

    return best_model, search.best_params_
