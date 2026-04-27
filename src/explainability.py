"""
Step 8: Model Explainability using SHAP.
Explains individual and global predictions.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("outputs", exist_ok=True)


def explain_with_shap(model, X_train, X_test, feature_names, n_samples=100):
    """
    Generate SHAP summary and waterfall plots.
    Uses TreeExplainer for tree-based models.
    """
    print("\n" + "="*60)
    print("STEP 8: EXPLAINABILITY WITH SHAP")
    print("="*60)

    try:
        import shap

        # Sample for speed
        X_sample = X_test.iloc[:n_samples]

        print(f"\nComputing SHAP values for {n_samples} test samples...")
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # For binary classification, shap_values is a list [class0, class1]
        # Use class 1 (poisonous) values
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values

        # --- Summary Plot ---
        print("Generating SHAP summary plot...")
        plt.figure()
        shap.summary_plot(sv, X_sample, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig("outputs/shap_summary.png", bbox_inches="tight")
        plt.close()
        print("SHAP summary plot saved: outputs/shap_summary.png")

        # --- Bar Plot (mean |SHAP|) ---
        plt.figure()
        shap.summary_plot(sv, X_sample, feature_names=feature_names,
                          plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig("outputs/shap_bar.png", bbox_inches="tight")
        plt.close()
        print("SHAP bar plot saved    : outputs/shap_bar.png")

        # --- Single prediction waterfall ---
        print("\nSHAP explanation for first test sample:")
        expected_value = (
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[0],
                base_values=expected_value,
                data=X_sample.iloc[0].values,
                feature_names=feature_names,
            ),
            show=False,
        )
        plt.tight_layout()
        plt.savefig("outputs/shap_waterfall_sample0.png", bbox_inches="tight")
        plt.close()
        print("SHAP waterfall saved   : outputs/shap_waterfall_sample0.png")

    except ImportError:
        print("SHAP not installed. Run: pip install shap")
    except Exception as e:
        print(f"SHAP explanation failed: {e}")
