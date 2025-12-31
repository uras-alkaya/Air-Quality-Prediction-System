import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_PKL_PATH = os.path.join(current_dir, '..', 'models', 'data_regression.pkl')
MODEL_SAVE_PATH = os.path.join(current_dir, '..', 'models', 'best_regression_model.pkl')

# 1. LOAD PREPROCESSED DATA
print(f"Loading regression data from {DATA_PKL_PATH}...")

with open(DATA_PKL_PATH, 'rb') as f:
    data = pickle.load(f)

# Extract data components
X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
# We will need these later for saving the package
scaler_obj = data['scaler']
feature_names = data['feature_names']

# 2. DEFINE MODELS AND GRIDS
models = {
    "Linear_Regression": {
        "model": LinearRegression(),
        "params": {}
    },
    "Random_Forest": {
        "model": RandomForestRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20],
            "min_samples_split": [2, 5]
        }
    },
    "Gradient_Boosting": {
        "model": GradientBoostingRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5]
        }
    },
    "XGBoost": {
        "model": xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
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
best_r2 = -float("inf")

print("\nStarting Grid Search...")

for name, config in models.items():
    print(f"--> Training {name}...")
    
    # 3-Fold CV for speed
    grid = GridSearchCV(config["model"], config["params"], cv=3, scoring='r2', n_jobs=-1)
    grid.fit(X_train, y_train)
    
    # Evaluate on Test Set
    best_estimator = grid.best_estimator_
    y_pred = best_estimator.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"    Best Params: {grid.best_params_}")
    print(f"    Scores -> R2: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")
    
    # Update Winner
    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_model_obj = best_estimator

# 4. SAVE THE BEST MODEL PACKAGE
print(f"\n*** WINNER MODEL: {best_model_name} (R2: {best_r2:.4f}) ***")

if best_model_obj:    
    # Create a package with Model, Scaler and Feature Names
    save_package = {
        'model': best_model_obj,
        'scaler': scaler_obj,
        'feature_names': feature_names,
        'r2_score': best_r2,
        'model_name': best_model_name
    }

    with open(MODEL_SAVE_PATH, 'wb') as f:
        pickle.dump(save_package, f)
        
    print(f"Model package saved to '{MODEL_SAVE_PATH}'")