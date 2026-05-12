import streamlit as st
import requests
import uuid

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Web Browser Agent | NEXUS AI", page_icon="🌐", layout="wide")

st.title("🌐 Web Browser Automation Agent")
st.markdown("---")

# ℹ️ GUIDE SECTION
with st.sidebar:
    st.header("📖 How to Use")
    st.info("""
    **1. Describe the Action**
    Tell the agent what to do on a website in plain English.
    
    **2. Automated Steps**
    The AI converts your text into steps like:
    - *Navigate* to URL
    - *Click* on button/link
    - *Fill* out forms/search bars
    - *Scrape* specific data
    - *Screenshot* the result
    
    **3. Real-time Browser**
    Nexus launches a headless browser, executes the steps, and returns the data.
    """)
    
    st.divider()
    st.subheader("Example Instructions")
    st.code("Go to news.ycombinator.com and scrape the top 10 headlines.")
    st.code("Search for 'Tesla stock price' on Google and take a screenshot.")
    st.code("Navigate to example.com and tell me what the main heading is.")

# MAIN UI
st.subheader("🕹️ Remote Browser Control")
instruction = st.text_area("What should the browser do?", 
                          placeholder="e.g., 'Go to Wikipedia, search for Quantum Computing, and tell me the first paragraph.'",
                          height=100)

if st.button("Execute Browser Task", type="primary"):
    if instruction:
        with st.spinner("Launching browser and performing actions..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat/",
                    json={"session_id": f"browser_{uuid.uuid4().hex[:6]}", "message": instruction},
                    timeout=180
                )
                response.raise_for_status()
                result = response.json()
                
                st.success("Browser Task Completed!")
                
                # Show Response
                st.markdown("### 📝 Results Summary")
                st.markdown(result.get("response", ""))
                
                # Show Screenshots if any
                if "data" in result and result["data"].get("screenshot_path"):
                    st.divider()
                    st.markdown("### 📸 Result Screenshot")
                    # Note: Since the backend saves to a local path, we might need a way to serve these
                    # For now, we display the path or a message.
                    st.image(result["data"]["screenshot_path"], caption="Captured from browser")
                
                # Show Scraped Data
                if "data" in result and result["data"].get("scraped_data"):
                    st.divider()
                    st.markdown("### 📊 Scraped Information")
                    for i, text in enumerate(result["data"]["scraped_data"]):
                        with st.expander(f"Scraped Block {i+1}"):
                            st.write(text)
                
                # Show Steps
                if "data" in result and result["data"].get("steps_executed"):
                    with st.expander("Show Execution Steps"):
                        st.json(result["data"]["steps_executed"])
                
            except Exception as e:
                st.error(f"Browser automation failed: {str(e)}")
    else:
        st.warning("Please enter an instruction.")
