Random Forest bot detector. Features are tabular/graph degrees. If using cuML, trained on GPU.
aBot Detection Model – Usage Guide

This folder contains a trained Random Forest model for Twitter bot detection.
The model was trained on the TwiBot dataset and saved as a .pkl (for cuML/GPU) or .joblib (for sklearn/CPU) file, along with the feature list used during training.

📁 Files Included
File	Description
rf_cuml.pkl (if present)	Trained Random Forest model using cuML (GPU)
rf_sklearn.joblib (if present)	Trained Random Forest model using scikit-learn (CPU)
features.json	List of feature names used as model input
README.txt	Instructions for using this model

Only one of the model files will exist depending on whether the model was trained on GPU or CPU.

✅ Requirements

To load and use the model, you need:

pip install scikit-learn pandas numpy


If using the GPU/cuML model:

pip install cuml-cu12 --extra-index-url=https://pypi.nvidia.com

🚀 Loading the Model
import os
import pickle
import json
import joblib

def load_model_artifacts(model_dir):
    model_path_cuml = os.path.join(model_dir, "rf_cuml.pkl")
    model_path_sk   = os.path.join(model_dir, "rf_sklearn.joblib")

    # Load model
    if os.path.exists(model_path_cuml):
        with open(model_path_cuml, "rb") as f:
            model = pickle.load(f)
        using_cuml = True
        print("Loaded cuML GPU RandomForest model.")
    else:
        model = joblib.load(model_path_sk)
        using_cuml = False
        print("Loaded scikit-learn CPU RandomForest model.")

    # Load input feature names
    with open(os.path.join(model_dir, "features.json"), "r") as f:
        features = json.load(f)

    return model, features, using_cuml

model, FEATURES, using_cuml = load_model_artifacts("./bot_rf_artifacts")

🔮 Making Predictions on New Data

Your input data must contain the same features used during training.

import pandas as pd
import numpy as np

def predict_bot_probability(model, using_cuml, df_raw, features):
    # Add missing columns if any
    for feat in features:
        if feat not in df_raw.columns:
            df_raw[feat] = 0

    X = df_raw[features].replace([np.inf, -np.inf], np.nan).fillna(0)

    if using_cuml:
        X = X.astype("float32").values
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.predict_proba(X)[:, 1]

    return proba

# Example:
scores = predict_bot_probability(model, using_cuml, df, FEATURES)
print(scores[:5])

📌 Important Notes

The model expects the same features and preprocessing used during training.

If new data is missing a feature, it will be filled with 0 (default).

If using the GPU .pkl model, ensure your environment has CUDA + cuML installed.


