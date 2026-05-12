import streamlit as st
import requests
import pandas as pd
import json

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Data & Analysis | NEXUS AI", page_icon="📈", layout="wide")

st.title("📈 Data & Analytics Engine")

st.markdown("Upload CSV, Excel, or SQLITE databases for AI profiling and forecasting.")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv", "xlsx", "sqlite", "db"])

if uploaded_file is not None:
    # First save it to the backend via the API
    if st.button("Upload and Analyze"):
        with st.spinner("Uploading file to backend..."):
            try:
                # We need to send it as multipart form data
                files = {"files": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                upload_res = requests.post(f"{API_URL}/files/upload", files=files)
                upload_res.raise_for_status()
                result = upload_res.json()
                
                if result.get("results") and result["results"][0]["status"] == "success":
                    file_path = result["results"][0]["path"]
                    st.success(f"File uploaded successfully! Document ID: {result['results'][0]['doc_id']}")
                    
                    # Now trigger analysis
                    with st.spinner("AI profiling data (this might take a minute)..."):
                        analysis_res = requests.post(f"{API_URL}/data/analyze", json={"file_path": file_path})
                        analysis_res.raise_for_status()
                        profile = analysis_res.json().get("profile", {})
                        
                        st.subheader("Data Profile Report")
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Rows", profile.get("rows", 0))
                        col2.metric("Columns", profile.get("columns", 0))
                        col3.metric("Missing Values", sum(profile.get("missing_values", {}).values()))
                        
                        st.markdown("### Schema & Types")
                        st.json(profile.get("dtypes", {}))
                        
                        st.markdown("### Numeric Summary")
                        st.dataframe(pd.DataFrame(profile.get("numeric_summary", {})).T)
                else:
                    st.error("Upload failed.")
            except Exception as e:
                st.error(f"Error communicating with backend: {str(e)}")
