import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os 

# --- PATH CONFIGURATION ---
# We use relative paths to navigate folders
current_dir = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(current_dir, '..', 'data', 'city_day.csv')
PROCESSED_DATA_PATH = os.path.join(current_dir, '..', 'data', 'city_day_processed.csv')
ENCODERS_PATH = os.path.join(current_dir, '..', 'models', 'encoders.pkl')

# 1. LOAD DATA
print(f"Loading data from {DATA_PATH}...")
df = pd.read_csv(DATA_PATH)
print(f"Original Dataset Shape: {df.shape}")

# 2. DATA IMPUTATION
# Fill missing values to prevent data loss.
# Fill numeric columns with mean
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Fill categorical columns with mode
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        top_value = df[col].mode()[0]
        df[col] = df[col].fillna(top_value)

print(f"Shape after imputation: {df.shape} (No data loss!)")

# 3. OUTLIER DETECTION & TREATMENT (IQR Method)
print("\n--- Outlier Detection & Treatment ---")
print(f"Shape before outlier treatment: {df.shape}")

# Select numeric columns only
numeric_cols = df.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    # Calculate Q1, Q3, and IQR
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    
    # Define bounds (Using 1.5 IQR is standard for capping)
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = np.where(df[col] > upper_bound, upper_bound,
                       np.where(df[col] < lower_bound, lower_bound, df[col]))

print(f"Shape after outlier treatment: {df.shape}")
print("Note: Outliers were capped (clamped) to bounds. No rows were removed.")

# 4. FEATURE ENGINEERING
# Convert Date to datetime object
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Extract date features
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day

# Create weekend flag (1: Sat/Sun, 0: Weekday)
df['Is_Weekend'] = df['Date'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)

# Assign season based on month
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Summer'
    elif month in [6, 7, 8, 9]:
        return 'Monsoon'
    else:
        return 'Post_Monsoon'

df['Season'] = df['Month'].apply(get_season)
df['BTX_Total'] = df['Benzene'] + df['Toluene'] + df['Xylene']

# Drop original Date column
df = df.drop(columns=['Date'])

# 5. LABEL ENCODING
# Encode categorical features for future modeling steps.
le_city = LabelEncoder()
df['City_Code'] = le_city.fit_transform(df['City'])

le_season = LabelEncoder()
df['Season_Code'] = le_season.fit_transform(df['Season'])

le_bucket = LabelEncoder()
df['AQI_Bucket_Code'] = le_bucket.fit_transform(df['AQI_Bucket'])

# 6. SAVING ENCODERS
print(f"Saving encoders to {ENCODERS_PATH}...")
encoders = {
    'le_city': le_city,
    'le_season': le_season,
    'le_bucket': le_bucket
}
with open(ENCODERS_PATH, 'wb') as f:
    pickle.dump(encoders, f)

print("Encoders have been saved to 'encoders.pkl'.")
print("\n--- Processing Summary ---")
print("New Features: Year, Month, Day, Is_Weekend, Season, BTX_Total")
print("Encoded Columns: City_Code, Season_Code, AQI_Bucket_Code")
print(f"Final Dataset Shape: {df.shape}")

# Save Processed Data to 'data' folder
print(f"Saving processed data to {PROCESSED_DATA_PATH}...")
df.to_csv(PROCESSED_DATA_PATH, index=False)
print("Feature Engineering completed successfully.")