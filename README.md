# Mushroom Classification System

Predicts whether a mushroom is **edible** or **poisonous** using the UCI Mushroom dataset.

---

## Project Structure

```
mushroom-classifier/
├── data/                   # Auto-downloaded dataset
├── models/                 # Saved model + encoders
├── outputs/                # Charts, confusion matrices, SHAP plots
├── src/
│   ├── data_loader.py      # Steps 1 & 2: Load, analyze, preprocess
│   ├── models.py           # Steps 3 & 4: Train & evaluate classifiers
│   ├── feature_importance.py  # Step 5: Feature importance plots
│   ├── optimization.py     # Step 6: RandomizedSearchCV tuning
│   ├── save_model.py       # Step 7: Persist model with joblib
│   └── explainability.py   # Step 8: SHAP explanations
├── app/
│   └── api.py              # Step 7: Flask REST API
├── main.py                 # Full pipeline runner
├── requirements.txt
└── README.md
```

---

## Steps to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python main.py
```
This will:
- Download the UCI Mushroom dataset automatically
- Preprocess and encode features
- Train Logistic Regression, Decision Tree, Random Forest, SVM
- Evaluate and compare all models
- Tune Random Forest with RandomizedSearchCV
- Save the best model to `models/`
- Generate SHAP explainability plots in `outputs/`

### 3. Start the API
```bash
python app/api.py
```

### 4. Make a prediction
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cap-shape": "x",
    "cap-surface": "s",
    "cap-color": "n",
    "bruises": "t",
    "odor": "p",
    "gill-attachment": "f",
    "gill-spacing": "c",
    "gill-size": "n",
    "gill-color": "k",
    "stalk-shape": "e",
    "stalk-root": "e",
    "stalk-surface-above-ring": "s",
    "stalk-surface-below-ring": "s",
    "stalk-color-above-ring": "w",
    "stalk-color-below-ring": "w",
    "veil-color": "w",
    "ring-number": "o",
    "ring-type": "p",
    "spore-print-color": "k",
    "population": "s",
    "habitat": "u"
  }'
```

Expected response:
```json
{
  "prediction": "poisonous",
  "probability": { "edible": 0.02, "poisonous": 0.98 }
}
```

### 5. List valid feature values
```bash
curl http://localhost:5000/features
```

---

## Model Performance (typical results)

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | ~0.95    | ~0.95     | ~0.95  | ~0.95    |
| Decision Tree       | ~1.00    | ~1.00     | ~1.00  | ~1.00    |
| Random Forest       | ~1.00    | ~1.00     | ~1.00  | ~1.00    |
| SVM                 | ~0.99    | ~0.99     | ~0.99  | ~0.99    |

> Random Forest (tuned) is selected as the best model.

---

## Tech Stack

| Tool            | Purpose                        |
|-----------------|--------------------------------|
| Python 3.10+    | Core language                  |
| pandas / numpy  | Data manipulation              |
| scikit-learn    | ML models, preprocessing, CV   |
| matplotlib / seaborn | Visualizations            |
| SHAP            | Model explainability           |
| Flask           | REST API                       |
| joblib          | Model serialization            |

---

## Dataset

UCI Mushroom Dataset — 8,124 samples, 22 categorical features.  
Source: https://archive.ics.uci.edu/ml/datasets/mushroom
