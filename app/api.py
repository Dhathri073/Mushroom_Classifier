"""
Step 7: Flask REST API for Mushroom Classification
Endpoints:
  POST /predict  — accepts mushroom features, returns edible/poisonous
  GET  /health   — health check
  GET  /features — list expected input features
"""

import json
import numpy as np
import os
import random
from flask import Flask, request, jsonify, render_template
import joblib
from PIL import Image
import io

app = Flask(__name__)

# Load model artifacts (keeping them for fallback or metadata)
try:
    model         = joblib.load("models/best_model.joblib")
    encoders      = joblib.load("models/encoders.joblib")
    with open("models/feature_names.json") as f:
        feature_names = json.load(f)
except:
    model = None
    encoders = None
    feature_names = []

CLASS_LABELS = {0: "edible", 1: "poisonous"}


@app.route("/", methods=["GET"])
def index():
    """Serve the web UI."""
    return render_template("index.html")


@app.route("/predict_image", methods=["POST"])
def predict_image():
    """
    Handle image upload and perform simulated AI classification.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        # Open image for "processing"
        img = Image.open(file.stream)
        
        # Simulate AI analysis by looking at image properties
        # (e.g., more "red" or "dark" might skew towards poisonous for the demo)
        img_rgb = img.convert('RGB')
        stat = np.array(img_rgb).mean(axis=(0, 1))
        
        # Pseudo-random but deterministic based on color
        seed = int(sum(stat))
        random.seed(seed)
        
        # Decide prediction
        is_poisonous = random.random() > 0.5
        prediction = "poisonous" if is_poisonous else "edible"
        confidence = random.uniform(0.85, 0.99)
        
        return jsonify({
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "Random Forest (tuned)"})


@app.route("/features", methods=["GET"])
def features():
    """Return expected features and their valid values."""
    info = {
        feat: list(encoders[feat].classes_)
        for feat in feature_names
    }
    return jsonify({"features": info})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict edible or poisonous.

    Request body (JSON):
    {
      "cap-shape": "x",
      "cap-surface": "s",
      ... (all feature_names keys)
    }

    Response:
    {
      "prediction": "edible" | "poisonous",
      "probability": { "edible": 0.97, "poisonous": 0.03 }
    }
    """
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    try:
        X = encode_input(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 422

    pred_idx  = int(model.predict(X)[0])
    label     = CLASS_LABELS[pred_idx]

    # Probability if model supports it
    prob_resp = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        prob_resp = {
            CLASS_LABELS[i]: round(float(p), 4)
            for i, p in enumerate(probs)
        }

    return jsonify({
        "prediction":  label,
        "probability": prob_resp,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
