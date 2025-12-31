import pandas as pd
import pickle
import os
import uuid
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 1. SETUP AND PATH CONFIGURATION
app = FastAPI(
    title="Air Quality Prediction & Alert API",
    description="Scientific predictions + CRUD Alert System.",
    version="6.0"
)

current_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(current_dir, '..', 'models')

# Define file paths
REG_MODEL_PATH = os.path.join(models_dir, 'best_regression_model.pkl')
CLASS_MODEL_PATH = os.path.join(models_dir, 'best_classification_model.pkl')
ENCODERS_PATH = os.path.join(models_dir, 'encoders.pkl')

print("--- Starting API ---")

# 2. LOAD MODELS AND ENCODERS
try:
    with open(REG_MODEL_PATH, 'rb') as f:
        reg_package = pickle.load(f)
        reg_model = reg_package['model']
        reg_scaler = reg_package['scaler']
        reg_features = reg_package['feature_names']

    with open(CLASS_MODEL_PATH, 'rb') as f:
        class_package = pickle.load(f)
        class_model = class_package['model']
        class_scaler = class_package['scaler']
        class_features = class_package['feature_names']

    with open(ENCODERS_PATH, 'rb') as f:
        encoders = pickle.load(f)
        le_city = encoders['le_city']
        le_season = encoders['le_season']
        le_bucket = encoders['le_bucket']
        
    print("-> Models loaded successfully.")

except FileNotFoundError as e:
    print(f"ERROR: Files not found! {e}")

# 3. DATA SCHEMAS
class AirQualityInput(BaseModel):
    City: str
    Season: str
    Date: str      
    PM2_5: float
    PM10: float
    NO: float
    NO2: float
    NOx: float
    NH3: float
    CO: float
    SO2: float
    O3: float
    Benzene: float
    Toluene: float
    Xylene: float

# Alert System Schema
class AlertInput(BaseModel):
    city_name: str
    aqi_threshold: float  
    contact_email: str 

class AlertEntry(AlertInput):
    id: str

# 4. FAKE DATABASE (Memory)
alerts_db = [] 

# 5. HELPER FUNCTION
def prepare_input_dataframe(data: AirQualityInput, feature_columns):
    input_dict = data.dict()
    try:
        dt_obj = pd.to_datetime(input_dict['Date'], dayfirst=True)
        input_dict['Year'] = dt_obj.year
        input_dict['Month'] = dt_obj.month
        input_dict['Day'] = dt_obj.day
        input_dict['Is_Weekend'] = 1 if dt_obj.dayofweek >= 5 else 0
    except:
        raise HTTPException(status_code=400, detail="Invalid Date (DD.MM.YYYY)")
    
    input_dict['BTX_Total'] = input_dict['Benzene'] + input_dict['Toluene'] + input_dict['Xylene']
    
    try:
        raw_city = input_dict['City'].strip()
        raw_season = input_dict['Season'].strip()
        
        city_mapping = {c.lower(): c for c in le_city.classes_}
        season_mapping = {s.lower(): s for s in le_season.classes_}
        
        if raw_city.lower() not in city_mapping: raise ValueError(f"Unknown City: {raw_city}")
        if raw_season.lower() not in season_mapping: raise ValueError(f"Unknown Season: {raw_season}")

        input_dict['City_Code'] = le_city.transform([city_mapping[raw_city.lower()]])[0]
        input_dict['Season_Code'] = le_season.transform([season_mapping[raw_season.lower()]])[0]
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    df_input = pd.DataFrame([input_dict])
    df_input = df_input.rename(columns={'PM2_5': 'PM2.5'})
    
    try:
        return df_input[feature_columns]
    except KeyError as e:
        raise HTTPException(status_code=500, detail=f"Col missing: {e}")

# 6. API ENDPOINTS

@app.get("/")
def home():
    return {"message": "Air Quality API + Alert System Running"}

@app.get("/info/cities")
def get_cities():
    return {"cities": list(le_city.classes_)}

@app.get("/info/seasons")
def get_seasons():
    return {"seasons": list(le_season.classes_)}

@app.post("/predict/aqi")
def predict_aqi(input_data: AirQualityInput):
    df_ready = prepare_input_dataframe(input_data, reg_features)
    data_scaled = reg_scaler.transform(df_ready)
    prediction = reg_model.predict(data_scaled)
    return {
        "status": "success",
        "predicted_aqi": float(prediction[0]),
        "calculated_features": {
            "Date_Parsed": f"{df_ready['Day'].iloc[0]}/{df_ready['Month'].iloc[0]}/{df_ready['Year'].iloc[0]}",
            "Is_Weekend": int(df_ready['Is_Weekend'].iloc[0]),
            "BTX_Total": float(df_ready['BTX_Total'].iloc[0])
        }
    }

@app.post("/predict/bucket")
def predict_bucket(input_data: AirQualityInput):
    df_ready = prepare_input_dataframe(input_data, class_features)
    data_scaled = class_scaler.transform(df_ready)
    code = class_model.predict(data_scaled)[0]
    label = le_bucket.inverse_transform([int(code)])[0]
    return {
        "status": "success",
        "predicted_label": label
    }

# 7. ALERT SYSTEM ENDPOINTS (CRUD)
# READ (List all alerts)
@app.get("/alerts/", response_model=List[AlertEntry])
def get_alerts():
    return alerts_db

# CREATE (Add new alert)
@app.post("/alerts/", response_model=AlertEntry)
def create_alert(alert: AlertInput):
    new_alert = alert.dict()
    new_alert['id'] = str(uuid.uuid4())[:8] # Kısa ID
    alerts_db.append(new_alert)
    return new_alert

# UPDATE (Change threshold or city)
@app.put("/alerts/{alert_id}", response_model=AlertEntry)
def update_alert(alert_id: str, updated_alert: AlertInput):
    for index, entry in enumerate(alerts_db):
        if entry['id'] == alert_id:
            alerts_db[index] = updated_alert.dict()
            alerts_db[index]['id'] = alert_id
            return alerts_db[index]
    raise HTTPException(status_code=404, detail="Alert ID not found")

# DELETE (Remove alert)
@app.delete("/alerts/{alert_id}")
def delete_alert(alert_id: str):
    for index, entry in enumerate(alerts_db):
        if entry['id'] == alert_id:
            removed = alerts_db.pop(index)
            return {"status": "deleted", "alert": removed}
    raise HTTPException(status_code=404, detail="Alert ID not found")