import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.metrics import confusion_matrix, r2_score, f1_score

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = current_dir
print(f"Images will be saved to: {SAVE_DIR}")

# Define Models Directory
MODELS_DIR = os.path.join(current_dir, '..', 'models') 

CLASS_DATA_PATH = os.path.join(MODELS_DIR, 'data_classification.pkl')
REG_DATA_PATH = os.path.join(MODELS_DIR, 'data_regression.pkl')
BEST_CLASS_MODEL = os.path.join(MODELS_DIR, 'best_classification_model.pkl')
BEST_REG_MODEL = os.path.join(MODELS_DIR, 'best_regression_model.pkl')

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 1. LEFT PLOT: CLASSIFICATION (Confusion Matrix)
try:
    print("Loading classification data...")
    with open(CLASS_DATA_PATH, 'rb') as f:
        data_cls = pickle.load(f)
    
    with open(BEST_CLASS_MODEL, 'rb') as f:
        pkg_cls = pickle.load(f)
        
    model_cls = pkg_cls['model']
    X_test_cls = data_cls['X_test']
    y_test_cls = data_cls['y_test']
    
    # Prediction
    y_pred_cls = model_cls.predict(X_test_cls)
    cm = confusion_matrix(y_test_cls, y_pred_cls)
    
    # Calculate F1 Score (Weighted)
    f1 = f1_score(y_test_cls, y_pred_cls, average='weighted')
    
    # Plotting
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title(f"Classification Result (F1 Score: {f1:.3f})\n(Best Model: {pkg_cls['model_name']})")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")
    print(f"Confusion Matrix plotted. F1 Score: {f1:.3f}")

except Exception as e:
    print(f"ERROR (Classification): {e}")
    axes[0].text(0.5, 0.5, 'Model File Not Found', ha='center')

# 2. RIGHT PLOT: REGRESSION (Actual vs Predicted)
try:
    print("Loading regression data...")
    with open(REG_DATA_PATH, 'rb') as f:
        data_reg = pickle.load(f)
        
    with open(BEST_REG_MODEL, 'rb') as f:
        pkg_reg = pickle.load(f)
        
    model_reg = pkg_reg['model']
    X_test_reg = data_reg['X_test']
    y_test_reg = data_reg['y_test']
    
    # Prediction & Metrics
    y_pred_reg = model_reg.predict(X_test_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)
    
    # Scatter Plot
    axes[1].scatter(y_test_reg, y_pred_reg, alpha=0.5, color='purple')
    
    # Identity Line (Perfect Prediction)
    p1 = max(max(y_pred_reg), max(y_test_reg))
    p2 = min(min(y_pred_reg), min(y_test_reg))
    axes[1].plot([p1, p2], [p1, p2], 'r--', lw=2) 
    
    axes[1].set_title(f"Regression Result (R2: {r2:.3f})\n(Best Model: {pkg_reg['model_name']})")
    axes[1].set_xlabel("Actual AQI")
    axes[1].set_ylabel("Predicted AQI")
    print(f"Regression Scatter Plot plotted. R2 Score: {r2:.3f}")

except Exception as e:
    print(f"ERROR (Regression): {e}")
    axes[1].text(0.5, 0.5, 'Model File Not Found', ha='center')

plt.tight_layout()

# Save and Show (First Figure)
save_path_1 = os.path.join(SAVE_DIR, 'model_performance_metrics.png')
plt.savefig(save_path_1, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path_1}")
plt.show()

# 3. MODEL COMPARISON (Bar Charts)
# Classification (Metric: F1 Score)
class_models = ['Logistic Reg', 'Random Forest', 'Extra Trees', 'XGBoost']
class_scores = [0.668, 0.808, 0.801, 0.787]

# Regression (Metric: R2 Score)
reg_models = ['Linear Reg', 'Random Forest', 'Gradient Boost', 'XGBoost']
reg_scores = [0.791, 0.894, 0.893, 0.896]

# PLOT SETTINGS
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# LEFT PLOT: CLASSIFICATION
sns.barplot(x=class_models, y=class_scores, ax=axes[0], color='#1f77b4')
axes[0].set_title('Classification Model Comparison (F1 Score)', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, 1.0)
axes[0].set_ylabel('Weighted F1 Score')

# Add score labels on top of bars
for i, v in enumerate(class_scores):
    axes[0].text(i, v + 0.02, str(v), color='black', ha='center', fontweight='bold')

# RIGHT PLOT: REGRESSION
sns.barplot(x=reg_models, y=reg_scores, ax=axes[1], color='rebeccapurple')
axes[1].set_title('Regression Model Comparison (R2 Score)', fontsize=14, fontweight='bold')
axes[1].set_ylim(0, 1.0)
axes[1].set_ylabel('R2 Score')

# Add score labels on top of bars
for i, v in enumerate(reg_scores):
    axes[1].text(i, v + 0.02, str(v), color='black', ha='center', fontweight='bold')

plt.tight_layout()

# Save and Show (Second Figure)
save_path_2 = os.path.join(SAVE_DIR, 'model_comparison_scores.png')
plt.savefig(save_path_2, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path_2}")
plt.show()