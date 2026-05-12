import streamlit as st
import requests
import json
from loguru import logger

# Using the backend API URL
API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Dashboard | NEXUS AI", page_icon="📊", layout="wide")

st.title("📊 System Dashboard")

def fetch_health():
    try:
        response = requests.get(f"{API_URL}/system/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Failed to fetch system health: {e}")
        return None

health_data = fetch_health()

if health_data:
    st.markdown("### Resource Utilization")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>CPU Usage</h4>
            <h2>{}%</h2>
        </div>
        """.format(health_data.get("cpu_usage_percent", 0)), unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>Memory Usage</h4>
            <h2>{}%</h2>
            <small>{:.0f} MB Available</small>
        </div>
        """.format(health_data.get("memory_usage_percent", 0), health_data.get("memory_available_mb", 0)), unsafe_allow_html=True)
        
    with col3:
        status_color = "#00ff00" if health_data.get("ollama_status") == "online" else "#ff0000"
        st.markdown("""
        <div class="metric-card">
            <h4>Ollama Engine</h4>
            <h2 style="color: {}">{}</h2>
        </div>
        """.format(status_color, str(health_data.get("ollama_status")).upper()), unsafe_allow_html=True)
        
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h4>Target GPU</h4>
            <h2>{}</h2>
        </div>
        """.format(health_data.get("gpu", "N/A")), unsafe_allow_html=True)
else:
    st.error("Failed to connect to backend API. Ensure FastAPI is running on port 8000.")
