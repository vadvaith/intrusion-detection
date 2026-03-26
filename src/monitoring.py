import os
import pandas as pd
import joblib
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from preprocess import load_data
from config import BASE_DIR, MODEL_DIR, CATEGORICAL_COLS, NUMERIC_COLS, BINARY_COLS

REPORTS_DIR = os.path.join(BASE_DIR, "monitoring_reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

def generate_drift_report(reference_df, current_df, preprocessor, feature_cols, model, suffix=""):
    print(f"Generating drift report {suffix}...")
    
    # We want to use original columns for DataDrift, but we need target prediction for TargetDrift
    # Reference Pipeline
    ref_X = reference_df[feature_cols]
    ref_y = reference_df["label"]
    ref_X_trans = preprocessor.transform(ref_X)
    ref_preds = model.predict(ref_X_trans)
    
    # Add predictions for evidently
    reference_ev, current_ev = reference_df.copy(), current_df.copy()
    reference_ev["prediction"] = ref_preds
    reference_ev["target"] = ref_y
    
    # Current Pipeline
    cur_X = current_df[feature_cols]
    cur_y = current_df["label"]
    cur_X_trans = preprocessor.transform(cur_X)
    cur_preds = model.predict(cur_X_trans)
    
    current_ev["prediction"] = cur_preds
    current_ev["target"] = cur_y
    
    report = Report(metrics=[
        DataDriftPreset(),
        TargetDriftPreset()
    ])
    
    # Determine the column mapping
    from evidently.pipeline.column_mapping import ColumnMapping
    column_mapping = ColumnMapping()
    
    column_mapping.target = 'target'
    column_mapping.prediction = 'prediction'
    column_mapping.numerical_features = NUMERIC_COLS + BINARY_COLS
    column_mapping.categorical_features = CATEGORICAL_COLS
    
    report.run(reference_data=reference_ev, current_data=current_ev, column_mapping=column_mapping)
    
    report_path = os.path.join(REPORTS_DIR, f"drift_report_{suffix}.html")
    report.save_html(report_path)
    print(f"Drift report saved to {report_path}")
    
    # You could also extract summary dict and check if drift detected
    # drift_data = report.as_dict()
    # drift_detected = drift_data['metrics'][0]['result']['dataset_drift']
    # return drift_detected
    return report_path

if __name__ == "__main__":
    train_df = load_data("KDDTrain+.txt")
    test_df = load_data("KDDTest+.txt")
    
    # Let's simulate streaming by splitting test into two windows
    mid = len(test_df) // 2
    window_1 = test_df.iloc[:mid]
    window_2 = test_df.iloc[mid:]
    
    # Load assets
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.joblib"))
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    
    # Train is our reference
    generate_drift_report(train_df, window_1, preprocessor, feature_cols, model, suffix="window1")
    generate_drift_report(train_df, window_2, preprocessor, feature_cols, model, suffix="window2")
