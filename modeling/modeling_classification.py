import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_PKL_PATH = os.path.join(current_dir, '..', 'models', 'data_classification.pkl')
MODEL_SAVE_PATH = os.path.join(current_dir, '..', 'models', 'best_classification_model.pkl')

# 1. LOAD PREPROCESSED DATA
print(f"Loading classification data from {DATA_PKL_PATH}...")

with open(DATA_PKL_PATH, 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
scaler_obj = data['scaler']
feature_names = data['feature_names']

# 2. DEFINE MODELS AND GRIDS
models = {
    "Logistic_Regression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "C": [0.1, 1, 10],
            "solver": ['lbfgs']
        }
    },
    "Random_Forest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20],
            "min_samples_split": [2, 5]
        }
    },
    "Extra_Trees": {
        "model": ExtraTreesClassifier(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20],
            "min_samples_split": [2, 5]
        }
    },
    "XGBoost": {
        "model": xgb.XGBClassifier(eval_metric='mlogloss', random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 6]
        }
    }
}

# 3. GRID SEARCH AND EVALUATION
best_model_obj = None
best_model_name = ""
best_f1 = 0.0

print("\nStarting Grid Search (Optimizing for F1 Score)...")

for name, config in models.items():
    print(f"--> Training {name}...")
    
    # Optimize for F1 Weighted score
    grid = GridSearchCV(config["model"], config["params"], cv=3, scoring='f1_weighted', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    # Evaluate on Test Set
    best_estimator = grid.best_estimator_
    y_pred = best_estimator.predict(X_test)
    
    # Calculate Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"    Best Params: {grid.best_params_}")
    print(f"    Scores -> F1 Score: {f1:.4f} | Accuracy: {acc:.4f}")
    print(f"    Confusion Matrix:\n{cm}")
    
    # Update Winner based on F1 Score
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_model_obj = best_estimator

# 4. SAVE THE BEST MODEL PACKAGE
print(f"\n*** WINNER MODEL: {best_model_name} (F1 Score: {best_f1:.4f}) ***")

if best_model_obj:   
    # Save Model, Scaler, and Metadata
    save_package = {
        'model': best_model_obj,
        'scaler': scaler_obj,
        'feature_names': feature_names,
        'f1_score': best_f1,
        'model_name': best_model_name
    }

    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(save_package, f)
        
    print(f"Model package saved to '{MODEL_SAVE_PATH}'")
    
    # Detailed Classification Report
    print("\nDetailed Report for Winner:")
    y_pred_best = best_model_obj.predict(X_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_best))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_best))