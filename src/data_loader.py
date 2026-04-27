"""
Step 1 & 2: Data Loading, Understanding, and Preprocessing
Downloads the UCI Mushroom dataset and prepares it for modeling.
"""

import pandas as pd
import numpy as np
import os
import urllib.request

# Column names for the UCI Mushroom dataset
COLUMN_NAMES = [
    "class", "cap-shape", "cap-surface", "cap-color", "bruises",
    "odor", "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat"
]

# Human-readable descriptions for each feature
FEATURE_DESCRIPTIONS = {
    "class":                    "Target: edible (e) or poisonous (p)",
    "cap-shape":                "Shape of mushroom cap: bell, conical, convex, flat, knobbed, sunken",
    "cap-surface":              "Surface texture of cap: fibrous, grooves, scaly, smooth",
    "cap-color":                "Color of cap: brown, buff, cinnamon, gray, green, pink, purple, red, white, yellow",
    "bruises":                  "Whether mushroom bruises: yes or no",
    "odor":                     "Smell: almond, anise, creosote, fishy, foul, musty, none, pungent, spicy",
    "gill-attachment":          "How gills attach to stalk: attached, descending, free, notched",
    "gill-spacing":             "Spacing between gills: close, crowded, distant",
    "gill-size":                "Size of gills: broad or narrow",
    "gill-color":               "Color of gills",
    "stalk-shape":              "Shape of stalk: enlarging or tapering",
    "stalk-root":               "Root type of stalk: bulbous, club, cup, equal, rhizomorphs, rooted, missing",
    "stalk-surface-above-ring": "Stalk surface above ring: fibrous, scaly, silky, smooth",
    "stalk-surface-below-ring": "Stalk surface below ring: fibrous, scaly, silky, smooth",
    "stalk-color-above-ring":   "Stalk color above ring",
    "stalk-color-below-ring":   "Stalk color below ring",
    "veil-type":                "Type of veil: partial or universal",
    "veil-color":               "Color of veil: brown, orange, white, yellow",
    "ring-number":              "Number of rings: none, one, two",
    "ring-type":                "Type of ring: cobwebby, evanescent, flaring, large, none, pendant, sheathing, zone",
    "spore-print-color":        "Color of spore print",
    "population":               "Population density: abundant, clustered, numerous, scattered, several, solitary",
    "habitat":                  "Habitat: grasses, leaves, meadows, paths, urban, waste, woods",
}

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
DATA_PATH = "data/mushrooms.csv"


def download_dataset():
    """Download the UCI Mushroom dataset if not already present."""
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("Downloading UCI Mushroom dataset...")
        urllib.request.urlretrieve(UCI_URL, DATA_PATH)
        print(f"Dataset saved to {DATA_PATH}")
    else:
        print(f"Dataset already exists at {DATA_PATH}")


def load_data() -> pd.DataFrame:
    """Load dataset and assign column names."""
    download_dataset()
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMN_NAMES)
    print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def analyze_data(df: pd.DataFrame):
    """Step 1: Understand the dataset — types, nulls, distributions."""
    print("\n" + "="*60)
    print("STEP 1: DATA UNDERSTANDING")
    print("="*60)

    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values (raw '?' entries) ---")
    # UCI dataset uses '?' for missing values
    missing = (df == '?').sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("No '?' missing values found.")
    else:
        print(missing)

    print("\n--- Class Distribution ---")
    counts = df["class"].value_counts()
    print(counts)
    print(f"  edible (e): {counts.get('e', 0)} | poisonous (p): {counts.get('p', 0)}")

    print("\n--- Feature Descriptions ---")
    for col, desc in FEATURE_DESCRIPTIONS.items():
        print(f"  {col:35s}: {desc}")

    return df


def preprocess_data(df: pd.DataFrame):
    """
    Step 2: Preprocessing
    - Replace '?' with NaN and impute with mode
    - Label encode all categorical columns
    - Return X, y, and the encoder mapping
    """
    print("\n" + "="*60)
    print("STEP 2: DATA PREPROCESSING")
    print("="*60)

    df = df.copy()

    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)

    # Impute missing values with column mode
    missing_cols = df.columns[df.isnull().any()].tolist()
    if missing_cols:
        print(f"\nImputing missing values in: {missing_cols}")
        for col in missing_cols:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  {col}: filled with mode='{mode_val}'")
    else:
        print("\nNo missing values to impute.")

    # Drop constant columns (e.g., veil-type is always 'p')
    constant_cols = [c for c in df.columns if df[c].nunique() == 1]
    if constant_cols:
        print(f"\nDropping constant columns: {constant_cols}")
        df.drop(columns=constant_cols, inplace=True)

    # Label encode all columns
    from sklearn.preprocessing import LabelEncoder
    encoders = {}
    for col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    print("\nLabel encoding applied to all columns.")
    print(f"Encoded class mapping: {dict(zip(encoders['class'].classes_, encoders['class'].transform(encoders['class'].classes_)))}")

    # Separate features and target
    X = df.drop(columns=["class"])
    y = df["class"]

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape:  {y.shape}")
    print(f"Target distribution:\n{y.value_counts()}")

    return X, y, encoders
