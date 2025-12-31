# 🌍 Air Quality Prediction & Alert System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.68%2B-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-red)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E)

**Developed an end-to-end AI system that integrates Scikit-learn models trained with visualization-supported analysis into FastAPI and Streamlit, offering real-time prediction and CRUD-based alert management.**

---

## 📸 Project Preview

![Dashboard Screenshot](screenshots/dashboard.png)

---

## 🚀 Key Features

### 1. 🧠 AI Core & Prediction
- **Regression Model:** Predicts real-time **AQI (Air Quality Index)** based on pollutants like PM2.5, NOx, and CO.
- **Classification Model:** Categorizes air quality (e.g., *Good, Moderate, Hazardous*) based on predicted values.
- **Smart Date Processing:** Automatically handles temporal features like seasons and weekends.

### 2. 📊 Data Visualization & Analysis
- Comprehensive analysis of data distributions, correlation matrices, and outlier detection.
- Model performance reporting with visualization tools (Confusion Matrix, R2 Score).

### 3. 🔔 Alert Management System (CRUD)
- Users can set **custom alerts** for specific cities.
- Full **Create, Read, Update, Delete** (CRUD) capabilities for managing alerts via the interface.

### 4. 💻 Modern User Interface
- **Streamlit-based** user-friendly dashboard.
- Gauge charts for visual AQI representation.
- Robust error handling and backend connection status checks.

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI, Pydantic
* **Frontend:** Streamlit, Plotly
* **Machine Learning:** Scikit-learn, Pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn

---

## ⚙️ Installation & Usage

Follow these steps to run the project locally.

### 1. Install Dependencies
Open a terminal in the project directory and run:
```bash
pip install -r requirements.txt
```

### 2. Start the Backend (API)
In the terminal, run the following command to start the FastAPI server:
```bash
uvicorn backend.main:app --reload
```
The API will start at: http://127.0.0.1:8000


### 3. Start the Frontend (Dashboard)
Open a new terminal window and run:
```bash
streamlit run frontend/app.py
```
The application will automatically open in your web browser.