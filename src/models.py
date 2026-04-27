"""
Step 3 & 4: Model Building and Evaluation
Trains multiple classifiers and evaluates them.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

os.makedirs("outputs", exist_ok=True)


def split_data(X, y, test_size=0.2, random_state=42):
    """80-20 train/test split."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def get_models():
    """Return a dict of classifiers to evaluate."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM":                 SVC(kernel="rbf", probability=True, random_state=42),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Train and evaluate a single model. Returns metrics dict."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "Model":     name,
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
    }

    print(f"\n--- {name} ---")
    print(f"  Accuracy : {metrics['Accuracy']:.4f}")
    print(f"  Precision: {metrics['Precision']:.4f}")
    print(f"  Recall   : {metrics['Recall']:.4f}")
    print(f"  F1-Score : {metrics['F1-Score']:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["edible", "poisonous"]))

    return metrics, model, y_pred


def plot_confusion_matrix(name, y_test, y_pred):
    """Save confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Edible", "Poisonous"],
                yticklabels=["Edible", "Poisonous"], ax=ax)
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    fname = f"outputs/cm_{name.replace(' ', '_').lower()}.png"
    plt.savefig(fname)
    plt.close()
    print(f"  Confusion matrix saved: {fname}")


def train_all_models(X_train, X_test, y_train, y_test):
    """
    Step 3 & 4: Train all models, evaluate, compare.
    Returns results DataFrame and dict of trained models.
    """
    print("\n" + "="*60)
    print("STEP 3 & 4: MODEL BUILDING & EVALUATION")
    print("="*60)

    models = get_models()
    results = []
    trained_models = {}

    for name, model in models.items():
        metrics, trained, y_pred = evaluate_model(
            name, model, X_train, X_test, y_train, y_test
        )
        plot_confusion_matrix(name, y_test, y_pred)
        results.append(metrics)
        trained_models[name] = trained

    results_df = pd.DataFrame(results).set_index("Model")

    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(results_df.to_string())

    # Bar chart comparison
    results_df.plot(kind="bar", figsize=(10, 6), ylim=(0.9, 1.01))
    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png")
    plt.close()
    print("\nComparison chart saved: outputs/model_comparison.png")

    best_name = results_df["F1-Score"].idxmax()
    print(f"\nBest model by F1-Score: {best_name} ({results_df.loc[best_name, 'F1-Score']:.4f})")

    return results_df, trained_models, best_name
