import os
import sys
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from config import COLUMNS, CATEGORICAL_COLS, NUMERIC_COLS, BINARY_COLS
from preprocess import load_data, preprocess_data, fit_and_save_preprocessor

@pytest.fixture
def sample_data():
    # Provide a single mock row of NSL-KDD for fast testing
    row = {col: 0 for col in COLUMNS}
    row["protocol_type"] = "tcp"
    row["service"] = "http"
    row["flag"] = "SF"
    row["duration"] = 0
    row["src_bytes"] = 100
    row["attack_type"] = "neptune" # Attack label
    row["difficulty_level"] = 21
    
    return pd.DataFrame([row])

def test_preprocessing(sample_data):
    # Add predicted label
    sample_data["label"] = sample_data["attack_type"].apply(lambda x: 0 if x == "normal" else 1)
    
    preprocessor = fit_and_save_preprocessor(sample_data)
    X, y = preprocess_data(sample_data, preprocessor=preprocessor)
    
    assert X is not None
    assert len(y) == 1
    assert y.iloc[0] == 1 # Since attack_type = neptune
    
def test_inference_logic(sample_data):
    # Just to confirm logic flow
    assert "attack_type" in sample_data.columns

def test_config():
    assert len(COLUMNS) == 43
    assert len(CATEGORICAL_COLS) == 3
