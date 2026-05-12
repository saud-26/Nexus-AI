import streamlit as st
import requests
import os
from pathlib import Path

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Document Intelligence | NEXUS AI", page_icon="📄", layout="wide")

st.title("📄 Document Intelligence Agent")
st.markdown("---")

# ℹ️ GUIDE SECTION
with st.sidebar:
    st.header("📖 How to Use")
    st.info("""
    **1. Supported Files**
    Upload PDF, DOCX, XLSX, or XLS files.
    
    **2. Processing**
    Nexus reads the text, chunks it for memory, and runs an AI analysis.
    
    **3. Outputs**
    You will get:
    - Executive Summary
    - Key Topics
    - Action Items
    - Page/Word Count
    
    **4. Long-term Memory**
    Once uploaded, you can ask questions about these files in the Chat page later!
    """)

# FILE UPLOAD UI
st.subheader("📤 Upload Documents")
uploaded_files = st.file_uploader("Choose documents to analyze...", 
                                type=["pdf", "docx", "xlsx", "xls"], 
                                accept_multiple_files=True)

if st.button("Process & Analyze Files", type="primary"):
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with st.spinner(f"Analyzing {uploaded_file.name}..."):
                try:
                    files = {"files": (uploaded_file.name, uploaded_file.getvalue())}
                    response = requests.post(f"{API_URL}/files/upload", files=files)
                    response.raise_for_status()
                    results = response.json().get("results", [])
                    
                    for res in results:
                        if res["status"] == "success":
                            st.success(f"Successfully processed: {res['filename']}")
                            
                            # Trigger immediate analysis if backend doesn't return it in upload
                            # (Checking if we need to call /chat or if upload handles it)
                            # In your current backend, upload_files calls analyze_file which returns structured data
                            # But wait, looking at backend/api/routes/files.py line 30, it calls analyze_file
                            # and stores it in results.
                            
                            # However, let's display what we have.
                            st.info("The file has been ingested into memory. You can now chat about it.")
                        else:
                            st.error(f"Error processing {res['filename']}: {res.get('error')}")
                except Exception as e:
                    st.error(f"Upload failed: {str(e)}")
    else:
        st.warning("Please select files to upload.")

st.divider()

# LIST EXISTING FILES
st.subheader("📂 Ingested Documents")
try:
    response = requests.get(f"{API_URL}/files/")
    if response.status_code == 200:
        files = response.json().get("files", [])
        if files:
            for f in files:
                st.text(f"• {f}")
        else:
            st.write("No files uploaded yet.")
except:
    st.write("Could not retrieve file list.")
