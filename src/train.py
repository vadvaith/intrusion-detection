import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from preprocess import load_data, preprocess_data, fit_and_save_preprocessor
from config import MODEL_DIR, MLFLOW_TRACKING_URI

def train_and_log_model(model_name, model, X_train, y_train, X_test, y_test):
    # Set the tracking URI.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    # Enable autologging.
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        print(f"Metrics for {model_name}: Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}, ROC AUC: {roc_auc:.4f}")
        
        # Log custom metrics
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        # Confusion matrix can optionally be saved as an image or JSON
        
        # MLflow autolog will automatically log metrics, params, and the model
        
        # Register the best model? Or just let Airflow handle deployment. 
        # For simplicity, let's just save locally as the active deployable model if it's RF.
        if model_name == "RandomForest":
            # Just keeping a local latest copy for simple API, although proper would be loading via MLFlow API.
            joblib.dump(model, os.path.join(MODEL_DIR, "model.joblib"))
            print("Saved active model to", MODEL_DIR)

if __name__ == "__main__":
    train_df = load_data("KDDTrain+.txt")
    test_df = load_data("KDDTest+.txt")
    
    print("Fitting preprocessor...")
    preprocessor = fit_and_save_preprocessor(train_df)
    
    print("Preprocessing data...")
    X_train, y_train = preprocess_data(train_df, preprocessor=preprocessor)
    X_test, y_test = preprocess_data(test_df, preprocessor=preprocessor)
    
    print(f"Train Shape: {X_train.shape}, Test Shape: {X_test.shape}")
    
    # Train Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    print("Training Logistic Regression...")
    train_and_log_model("LogisticRegression", lr, X_train, y_train, X_test, y_test)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    print("Training Random Forest...")
    train_and_log_model("RandomForest", rf, X_train, y_train, X_test, y_test)
