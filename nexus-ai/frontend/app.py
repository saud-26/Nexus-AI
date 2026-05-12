import streamlit as st

st.set_page_config(
    page_title="NEXUS AI Platform",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark-neon aesthetic
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #00d4ff !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #238636;
        color: white;
        border: 1px solid rgba(240, 246, 252, 0.1);
        border-radius: 6px;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #2ea043;
        border-color: #8b949e;
    }
    
    /* Cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

st.title("🌌 NEXUS AI")
st.subheader("Autonomous Local Business Operating System")

st.markdown("""
Welcome to **NEXUS AI**. Please select a module from the sidebar.

### Modules Available:
- 📊 **Dashboard**: System health and high-level KPIs.
- 💬 **Chat**: Interact with the general AI orchestrator.
- 📈 **Data**: Statistical analysis and visualization of CSV/Excel files.
- 📧 **Email**: Gmail integration, priority sorting, and draft generation.
- 🔍 **Research**: Deep web research and synthesized intelligence reports.
- 📄 **Files**: Document processing for PDFs, Word, and Excel files.
- 🌐 **Browser**: Autonomous web browsing and automation.
""")
