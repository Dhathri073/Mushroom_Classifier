"""
Step 7: Save the best model and feature metadata for deployment.
"""

import joblib
import os
import json

os.makedirs("models", exist_ok=True)


def save_model(model, encoders, feature_names, path="models/best_model.joblib"):
    """Persist model and encoders to disk."""
    joblib.dump(model, path)
    joblib.dump(encoders, "models/encoders.joblib")

    # Save feature names for the API
    with open("models/feature_names.json", "w") as f:
        json.dump(feature_names, f)

    print(f"\nModel saved      : {path}")
    print("Encoders saved   : models/encoders.joblib")
    print("Feature names    : models/feature_names.json")


def load_model(path="models/best_model.joblib"):
    """Load persisted model and encoders."""
    model    = joblib.load(path)
    encoders = joblib.load("models/encoders.joblib")
    with open("models/feature_names.json") as f:
        import json
        feature_names = json.load(f)
    return model, encoders, feature_names
