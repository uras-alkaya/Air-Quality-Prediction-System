import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import pickle
import os 

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))

INPUT_DATA_PATH = os.path.join(current_dir, '..', 'data', 'city_day_processed.csv')
REG_DATA_PKL = os.path.join(current_dir, '..', 'models', 'data_regression.pkl')
CLASS_DATA_PKL = os.path.join(current_dir, '..', 'models', 'data_classification.pkl')

# 1. LOAD PROCESSED DATA
print(f"Loading data from {INPUT_DATA_PATH}...")
df = pd.read_csv(INPUT_DATA_PATH)

# Drop non-numeric columns (keep encoded versions and BTX_Total)
drop_cols_general = ['City', 'AQI_Bucket', 'Season']
df_model = df.drop(columns=drop_cols_general)

# A. REGRESSION PREPROCESSING (Target: AQI)
print("\n--- Regression Preprocessing ---")

# 1. Features & Target
X_reg = df_model.drop(columns=['AQI', 'AQI_Bucket_Code'])
y_reg = df_model['AQI']

# 2. Train/Test Split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# 3. Scaling
# Fit only on Train to prevent data leakage!
scaler_reg = StandardScaler()
X_train_reg_scaled = scaler_reg.fit_transform(X_train_reg)
X_test_reg_scaled = scaler_reg.transform(X_test_reg)

# 4. Save Data
with open(REG_DATA_PKL, 'wb') as f:
    pickle.dump({
        'X_train': X_train_reg_scaled,
        'X_test': X_test_reg_scaled,
        'y_train': y_train_reg,
        'y_test': y_test_reg,
        'scaler': scaler_reg,
        'feature_names': X_reg.columns.tolist()
    }, f)

print(f"Regression data saved to {REG_DATA_PKL}")


# B. CLASSIFICATION PREPROCESSING (Target: AQI_Bucket_Code)
print("\n--- Classification Preprocessing ---")

# 1. Features & Target
X_class = df_model.drop(columns=['AQI', 'AQI_Bucket_Code'])
y_class = df_model['AQI_Bucket_Code']

# 2. Train/Test Split (Stratified)
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# 3. Balancing (Train Only)
# Combine for resampling
train_data = pd.concat([X_train_cls, y_train_cls], axis=1)
max_count = train_data['AQI_Bucket_Code'].value_counts().max()

df_balanced_list = []
for class_index in train_data['AQI_Bucket_Code'].unique():
    df_subset = train_data[train_data['AQI_Bucket_Code'] == class_index]
    # Upsample minority classes
    df_resampled = resample(df_subset, replace=True, n_samples=max_count, random_state=42)
    df_balanced_list.append(df_resampled)

train_data_balanced = pd.concat(df_balanced_list)

# Split back to X and y
X_train_cls_balanced = train_data_balanced.drop(columns=['AQI_Bucket_Code'])
y_train_cls_balanced = train_data_balanced['AQI_Bucket_Code']

print(f"Original Train Size: {len(X_train_cls)}")
print(f"Balanced Train Size: {len(X_train_cls_balanced)}")
print(f"Test Size (Natural): {len(X_test_cls)}")

# 4. Scaling
# Fit on balanced Train data
scaler_class = StandardScaler()
X_train_cls_scaled = scaler_class.fit_transform(X_train_cls_balanced)
X_test_cls_scaled = scaler_class.transform(X_test_cls)

# 5. Save Data
with open(CLASS_DATA_PKL, 'wb') as f:
    pickle.dump({
        'X_train': X_train_cls_scaled,
        'X_test': X_test_cls_scaled,
        'y_train': y_train_cls_balanced,
        'y_test': y_test_cls,
        'scaler': scaler_class,
        'feature_names': X_class.columns.tolist()
    }, f)

print(f"Classification data saved to {CLASS_DATA_PKL}")