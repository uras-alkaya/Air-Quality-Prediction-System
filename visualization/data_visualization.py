import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.utils import resample

# --- PATH CONFIGURATION ---
current_dir = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = current_dir
print(f"Images will be saved to: {SAVE_DIR}")

DATA_PATH = os.path.join(current_dir, '..', 'data', 'city_day.csv')

# 1. LOAD DATA (Raw Data)
print(f"Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)

# VISUALIZATION 1: AQI DISTRIBUTION (HISTOGRAM)
plt.figure(figsize=(10, 6))
# Dropna is used here just for plotting the histogram of available data
sns.histplot(df['AQI'].dropna(), bins=30, kde=True, color='skyblue')
plt.title('Distribution of AQI (Initial Data)')
plt.xlabel('AQI Value')
plt.ylabel('Frequency')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Save and Show
save_path = os.path.join(SAVE_DIR, '1_aqi_distribution.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()

# VISUALIZATION 2: CORRELATION MATRIX
# Select only numeric columns to find relationships
numeric_df = df.select_dtypes(include=[np.number])

# Calculate correlation
corr_matrix = numeric_df.corr()

plt.figure(figsize=(12, 10))
# Heatmap to visualize correlation
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Matrix (Initial Data)')

# Save and Show
save_path = os.path.join(SAVE_DIR, '2_correlation_matrix.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()

# --- STATISTICS ---
print("\n--- Descriptive Statistics (Initial Data) ---")
description = df.describe()
print(description)

# VISUALIZATION 3: MISSING VALUES HEATMAP
plt.figure(figsize=(12, 6))

# Custom Color Map Definition
custom_cmap = ListedColormap(['#20B2AA', '#d62728'])

# Create Heatmap
sns.heatmap(df.isnull(), cbar=False, cmap=custom_cmap, yticklabels=False)

plt.title('Missing Values Heatmap (Before Cleaning)')
plt.xlabel('Features')
plt.ylabel('Samples')

# Save and Show
save_path = os.path.join(SAVE_DIR, '3_missing_values.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()

# VISUALIZATION 4: OUTLIER TREATMENT (BEFORE / AFTER)
print("\n--- Visualizing Outlier Treatment (Capping) ---")

# We choose representative columns (Pollutants) to show the effect clearly.
cols_to_plot = ['PM2.5', 'PM10', 'NO2']

# 1. BEFORE CAPPING
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
sns.boxplot(data=df[cols_to_plot], color='#d62728') 
plt.title('Before Capping (With Extreme Outliers)')
plt.ylabel('Concentration')
plt.grid(axis='y', linestyle='--', alpha=0.3)

# 2. APPLY CAPPING SIMULATION
df_capped = df.copy()
for col in cols_to_plot:
    Q1 = df_capped[col].quantile(0.25)
    Q3 = df_capped[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Cap the outliers
    df_capped[col] = np.where(df_capped[col] > upper_bound, upper_bound,
                              np.where(df_capped[col] < lower_bound, lower_bound, df_capped[col]))

# 3. AFTER CAPPING
plt.subplot(1, 2, 2)
sns.boxplot(data=df_capped[cols_to_plot], color='#20B2AA')
plt.title('After Capping (Outliers Restricted)')
plt.ylabel('Concentration')
plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()

# Save and Show
save_path = os.path.join(SAVE_DIR, '4_outlier_treatment.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()


# VISUALIZATION 5: DATA BALANCING (BEFORE / AFTER)
print("\n--- Visualizing Data Balancing (Resampling) ---")

# Drop missing targets to avoid plotting errors
df_clean = df.dropna(subset=['AQI_Bucket'])

# 1. BEFORE RESAMPLING
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
sns.countplot(
    data=df_clean, 
    x='AQI_Bucket', 
    color='#d62728', 
    order=df_clean['AQI_Bucket'].value_counts().index
)
plt.title('Before Balancing (Imbalanced Classes)')
plt.xlabel('AQI Category')
plt.ylabel('Sample Count')
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.3)

# 2. APPLY RESAMPLING SIMULATION
max_count = df_clean['AQI_Bucket'].value_counts().max()
df_balanced_list = []

for class_label in df_clean['AQI_Bucket'].unique():
    df_subset = df_clean[df_clean['AQI_Bucket'] == class_label]
    # Upsample minority classes
    df_resampled = resample(df_subset, replace=True, n_samples=max_count, random_state=42)
    df_balanced_list.append(df_resampled)

df_balanced = pd.concat(df_balanced_list)

# 3. AFTER RESAMPLING
plt.subplot(1, 2, 2)
sns.countplot(
    data=df_balanced, 
    x='AQI_Bucket', 
    color='#20B2AA', 
    order=df_clean['AQI_Bucket'].value_counts().index
)
plt.title('After Balancing (Upsampling)')
plt.xlabel('AQI Category')
plt.ylabel('Sample Count')
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.tight_layout()

# Save and Show
save_path = os.path.join(SAVE_DIR, '5_data_balancing.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.show()