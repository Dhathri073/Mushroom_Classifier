"""
Step 5: Feature Importance
Visualizes which features most influence predictions.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)


def plot_feature_importance(model, feature_names, model_name="Random Forest"):
    """
    Plot feature importances from a tree-based model.
    Falls back to coefficient magnitudes for linear models.
    """
    print("\n" + "="*60)
    print("STEP 5: FEATURE IMPORTANCE")
    print("="*60)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = f"Feature Importances — {model_name}"
    elif hasattr(model, "coef_"):
        importances = abs(model.coef_[0])
        title = f"Feature Coefficients (abs) — {model_name}"
    else:
        print(f"  {model_name} does not expose feature importances.")
        return None

    importance_df = pd.DataFrame({
        "Feature":    feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=False)

    print("\nTop 10 most important features:")
    print(importance_df.head(10).to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=importance_df.head(15),
        x="Importance", y="Feature",
        palette="viridis", ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    fname = f"outputs/feature_importance_{model_name.replace(' ', '_').lower()}.png"
    plt.savefig(fname)
    plt.close()
    print(f"\nFeature importance chart saved: {fname}")

    return importance_df
