import streamlit as st
import requests
import uuid

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Deep Research | NEXUS AI", page_icon="🔍", layout="wide")

st.title("🔍 Deep Research Agent")
st.markdown("---")

# ℹ️ GUIDE SECTION
with st.sidebar:
    st.header("📖 How to Use")
    st.info("""
    **1. Enter a Query**
    Ask a detailed question or provide a topic you want to investigate.
    
    **2. Web Searching**
    The agent searches the live web using DuckDuckGo to find the latest info.
    
    **3. Content Scraping**
    It doesn't just look at snippets; it actually visits and reads the top websites.
    
    **4. AI Synthesis**
    Nexus combines all findings into a structured report with key facts and citations.
    """)
    
    st.divider()
    st.subheader("Trending Topics")
    if st.button("🚀 AI Agents 2024"):
        st.session_state.research_query = "Research the top autonomous AI agent frameworks released in 2024 and compare them."
    if st.button("💹 Nvidia Stock Analysis"):
        st.session_state.research_query = "Find latest analyst reports and news about Nvidia stock performance and future outlook."

# MAIN UI
st.subheader("🌐 Knowledge Investigation")
query = st.text_area("What would you like to research?", 
                     value=st.session_state.get("research_query", ""),
                     placeholder="e.g., 'What are the current best practices for multi-agent system architecture?'",
                     height=100)

if st.button("Start Deep Research", type="primary"):
    if query:
        with st.spinner("Searching the web and synthesizing report... This may take a minute."):
            try:
                response = requests.post(
                    f"{API_URL}/chat/",
                    json={"session_id": f"research_{uuid.uuid4().hex[:6]}", "message": query},
                    timeout=180
                )
                response.raise_for_status()
                result = response.json()
                
                st.success("Research Complete!")
                
                # Show Response
                st.markdown("### 📝 Research Summary")
                st.markdown(result.get("response", ""))
                
                # Show Structured Data
                if "data" in result:
                    data = result["data"]
                    
                    if "key_facts" in data:
                        st.markdown("### 📍 Key Facts")
                        for fact in data["key_facts"]:
                            st.write(f"• {fact}")
                    
                    if "sources" in data:
                        st.divider()
                        st.markdown("### 🔗 Sources Analyzed")
                        for i, source in enumerate(data["sources"]):
                            st.markdown(f"{i+1}. [{source['title']}]({source['url']})")
                
            except Exception as e:
                st.error(f"Research failed: {str(e)}")
    else:
        st.warning("Please enter a research topic.")
