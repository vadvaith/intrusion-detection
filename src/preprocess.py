import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from config import DATA_DIR, MODEL_DIR, COLUMNS, CATEGORICAL_COLS, NUMERIC_COLS, BINARY_COLS

def load_data(filename):
    filepath = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(filepath, names=COLUMNS)
    
    # Store attack subtype but create binary label (0: normal, 1: attack)
    df["label"] = df["attack_type"].apply(lambda x: 0 if x == "normal" else 1)
    return df

def fit_and_save_preprocessor(df):
    """Fits the preprocessor on training data and saves it."""
    # We drop 'attack_type', 'difficulty_level', and 'label' from the features
    feature_cols = CATEGORICAL_COLS + NUMERIC_COLS + BINARY_COLS
    
    X = df[feature_cols]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_COLS),
            ('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS),
            # BINARY_COLS remain as-is (passthrough)
        ],
        remainder='passthrough'
    )
    
    preprocessor.fit(X)
    
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.joblib"))
    print("Saved preprocessor to", MODEL_DIR)
    
    return preprocessor

def preprocess_data(df, preprocessor=None, feature_cols=None):
    """Transforms data using the preprocessor."""
    if preprocessor is None:
        preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    if feature_cols is None:
        feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.joblib"))
        
    X = df[feature_cols]
    y = df["label"]
    
    X_transformed = preprocessor.transform(X)
    return X_transformed, y

if __name__ == "__main__":
    train_df = load_data("KDDTrain+.txt")
    fit_and_save_preprocessor(train_df)
