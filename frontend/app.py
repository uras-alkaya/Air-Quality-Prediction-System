import streamlit as st
import requests
import datetime
import pandas as pd
import plotly.graph_objects as go

# 1. CONFIGURATION
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Air Quality AI Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. HELPER FUNCTIONS
def get_api_data(endpoint):
    """Fetches data from the backend API."""
    try:
        response = requests.get(f"{API_URL}{endpoint}")
        if response.status_code == 200:
            return response.json()
        return None
    except:
        st.error("🚨 Backend is offline! Please run 'uvicorn backend.main:app --reload'")
        st.stop()

def create_gauge_chart(value):
    """Generates a gauge chart using Plotly."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [None, 500], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "#444444"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#00e400'},
                {'range': [50, 100], 'color': '#ffff00'},
                {'range': [100, 200], 'color': '#ff7e00'},
                {'range': [200, 300], 'color': '#ff0000'},
                {'range': [300, 400], 'color': '#8f3f97'},
                {'range': [400, 500], 'color': '#7e0023'}
            ],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': value}
        }
    ))
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=300)
    return fig

def get_health_advice(category):
    """Returns health advice and status color."""
    category = category.lower()
    if "good" in category:
        return "🌲 **Air is Clean!** Perfect time for outdoor activities.", "success"
    elif "satisfactory" in category:
        return "🙂 **Acceptable Quality.** Safe for most people.", "success"
    elif "moderate" in category:
        return "😐 **Moderate Quality.** Sensitive groups should be careful.", "warning"
    elif "poor" in category:
        return "😷 **Polluted!** Wear a mask if you need to go outside.", "error"
    elif "severe" in category:
        return "☠️ **HAZARDOUS!** Stay indoors and close windows immediately.", "error"
    else:
        return f"⚠️ Status: {category.title()}", "info"

# 3. SIDEBAR (SHARED INPUTS)
st.sidebar.header("🛠️ Data Inputs")

# Fetch Data
cities_data = get_api_data("/info/cities")
seasons_data = get_api_data("/info/seasons")

# UX: Add Placeholder Options
city_list = ["Select City..."] + (cities_data['cities'] if cities_data else [])
season_list = ["Select Season..."] + (seasons_data['seasons'] if seasons_data else [])

# --- TAB STRUCTURE ---
tab1, tab2 = st.tabs(["📊 Prediction Dashboard", "🔔 Alert Manager"])

# TAB 1: PREDICTION DASHBOARD
with tab1:
    # --- Input Form ---
    with st.sidebar.form("prediction_form"):
        st.subheader("1. Location & Time")
        
        selected_city = st.selectbox("City", city_list)
        selected_season = st.selectbox("Season", season_list)
        
        selected_date_obj = st.date_input(
            "Date", 
            value=None, 
            min_value=datetime.date(2015, 1, 1),
            max_value=datetime.date(2030, 12, 31),
            format="DD.MM.YYYY"
        )

        st.markdown("---")
        st.subheader("2. Pollutants")
        
        with st.expander("Particulate Matter", expanded=True):
            pm25 = st.number_input("PM2.5", 0.0, 500.0, 45.0)
            pm10 = st.number_input("PM10", 0.0, 700.0, 80.0)
        
        with st.expander("Nitrogen Oxides", expanded=False):
            col_n1, col_n2 = st.columns(2)
            with col_n1:
                no = st.number_input("NO", 0.0, 250.0, 10.0)
                no2 = st.number_input("NO2", 0.0, 200.0, 20.0)
            with col_n2:
                nox = st.number_input("NOx", 0.0, 300.0, 15.0)
                nh3 = st.number_input("NH3", 0.0, 200.0, 5.0)

        with st.expander("Gases & Volatiles", expanded=False):
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                co = st.number_input("CO", 0.0, 20.0, 0.8)
                so2 = st.number_input("SO2", 0.0, 200.0, 12.0)
                o3 = st.number_input("O3", 0.0, 200.0, 30.0)
            with col_g2:
                benzene = st.number_input("Benzene", 0.0, 60.0, 2.5)
                toluene = st.number_input("Toluene", 0.0, 150.0, 5.0)
                xylene = st.number_input("Xylene", 0.0, 80.0, 1.0)
                
        submit_btn = st.form_submit_button("🚀 Analyze Air Quality", type="primary")

    # --- MAIN DASHBOARD OUTPUT ---
    st.title("🌍 Air Quality Prediction System")
    st.markdown("### Real-time AI Analysis Dashboard")

    if submit_btn:
        # VALIDATION
        if selected_city == "Select City..." or selected_season == "Select Season..." or selected_date_obj is None:
            st.warning("⚠️ Please select a valid City, Season, and Date from the sidebar!")
        else:
            formatted_date = selected_date_obj.strftime("%d.%m.%Y")
            
            payload = {
                "City": selected_city, "Season": selected_season, "Date": formatted_date,
                "PM2_5": pm25, "PM10": pm10, "NO": no, "NO2": no2, "NOx": nox, "NH3": nh3,
                "CO": co, "SO2": so2, "O3": o3, "Benzene": benzene, "Toluene": toluene, "Xylene": xylene
            }

            with st.spinner("🤖 AI is calculating..."):
                try:
                    res_reg = requests.post(f"{API_URL}/predict/aqi", json=payload)
                    res_cls = requests.post(f"{API_URL}/predict/bucket", json=payload)
                    
                    if res_reg.status_code == 200 and res_cls.status_code == 200:
                        data_reg = res_reg.json()
                        data_cls = res_cls.json()
                        
                        aqi_display = int(round(data_reg['predicted_aqi']))
                        category = data_cls['predicted_label']
                        
                        col_left, col_right = st.columns([1, 1.5])
                        
                        with col_left:
                            st.markdown(f"<h3 style='text-align: center;'>AQI Level: {aqi_display}</h3>", unsafe_allow_html=True)
                            st.plotly_chart(create_gauge_chart(aqi_display), use_container_width=True)
                        
                        with col_right:
                            st.markdown("### Analysis Result")
                            st.metric(label="Pollution Category", value=category)
                            
                            advice_text, box_type = get_health_advice(category)
                            if box_type == "success": st.success(advice_text)
                            elif box_type == "warning": st.warning(advice_text)
                            else: st.error(advice_text)
                            
                            with st.expander("📊 Technical Details"):
                                st.write(f"**Date:** {data_reg['calculated_features']['Date_Parsed']}")
                                st.write(f"**Weekend:** {'Yes' if data_reg['calculated_features']['Is_Weekend'] else 'No'}")
                                st.write(f"**BTX Total:** {data_reg['calculated_features']['BTX_Total']:.2f}")
                    else:
                        st.error("API Error! Check your input values.")
                except Exception as e:
                    st.error(f"Connection Failed: {e}")
    else:
        st.info("👈 Please select options and enter pollutant data from the sidebar.")
        st.markdown("""
        #### How it works?
        1. Select the **City**, **Season**, and **Date**.
        2. Enter sensor readings in the sidebar.
        3. Click **Analyze** to see AI predictions.
        """)

# TAB 2: ALERT MANAGER (CRUD SYSTEM)
with tab2:
    st.header("🔔 Manage Air Quality Alerts")
    st.markdown("Set thresholds for cities. If AQI exceeds this limit, we will alert you.")
    
    # --- 1. LIST ALERTS (READ) ---
    st.subheader("📋 Active Alerts")
    try:
        alerts = requests.get(f"{API_URL}/alerts/").json()
        if alerts:
            df_alerts = pd.DataFrame(alerts)
            st.dataframe(df_alerts, use_container_width=True)
        else:
            st.info("No alerts found. Create one below.")
    except:
        st.error("Could not fetch alerts.")

    st.markdown("---")
    
    # --- 2. CRUD OPERATIONS FORM ---
    c_create, c_update, c_delete = st.columns(3)
    
    # CREATE (Add)
    with c_create:
        st.subheader("➕ Create Alert")
        with st.form("create_alert"):
            new_city = st.selectbox("Target City", city_list, key="c_city")
            
            # UX FIX: Empty number input with placeholder
            new_limit = st.number_input(
                "AQI Threshold", 
                min_value=50, max_value=500, 
                value=None,
                placeholder="Select AQI Number...", 
                key="c_limit"
            )
            
            new_email = st.text_input("Email", placeholder="user@example.com", key="c_email")
            
            if st.form_submit_button("Add Alert"):
                # VALIDATION: Check if number is entered
                if new_city == "Select City..." or new_limit is None or not new_email:
                    st.warning("Please fill all fields correctly.")
                else:
                    data = {"city_name": new_city, "aqi_threshold": new_limit, "contact_email": new_email}
                    res = requests.post(f"{API_URL}/alerts/", json=data)
                    if res.status_code == 200:
                        st.success("Alert Created!")
                        st.rerun()

    # UPDATE
    with c_update:
        st.subheader("✏️ Update Alert")
        with st.form("update_alert"):
            alert_ids = [a['id'] for a in alerts] if alerts else []
            up_id_list = ["Select ID..."] + alert_ids
            selected_id_up = st.selectbox("Select ID to Update", up_id_list, key="u_id")
            
            up_city = st.selectbox("New City", city_list, key="u_city")
            
            # UX FIX: Empty number input
            up_limit = st.number_input(
                "New Threshold", 
                min_value=50, max_value=500, 
                value=None, 
                placeholder="Select AQI Number...", 
                key="u_limit"
            )
            
            up_email = st.text_input("New Email", placeholder="new@example.com", key="u_email")
            
            if st.form_submit_button("Update Alert"):
                if selected_id_up == "Select ID..." or up_city == "Select City..." or up_limit is None or not up_email:
                    st.warning("Please select valid ID and fill details.")
                else:
                    data = {"city_name": up_city, "aqi_threshold": up_limit, "contact_email": up_email}
                    res = requests.put(f"{API_URL}/alerts/{selected_id_up}", json=data)
                    if res.status_code == 200:
                        st.success("Alert Updated!")
                        st.rerun()

    # DELETE (Remove)
    with c_delete:
        st.subheader("❌ Delete Alert")
        with st.form("delete_alert"):
            del_id_list = ["Select ID..."] + (alert_ids if 'alert_ids' in locals() else [])
            selected_id_del = st.selectbox("Select ID to Delete", del_id_list, key="d_id")
            
            if st.form_submit_button("Delete Alert", type="primary"):
                if selected_id_del == "Select ID...":
                    st.warning("Please select an ID.")
                else:
                    res = requests.delete(f"{API_URL}/alerts/{selected_id_del}")
                    if res.status_code == 200:
                        st.success("Alert Deleted!")
                        st.rerun()