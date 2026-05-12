import streamlit as st
import requests
import uuid

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Email Automation | NEXUS AI", page_icon="📧", layout="wide")

st.title("📧 Email Automation Agent")
st.markdown("---")

# ℹ️ GUIDE SECTION
with st.sidebar:
    st.header("📖 How to Use")
    st.info("""
    **1. Connectivity**
    Ensure your Gmail is connected via OAuth (check `.env` for Google Client IDs).
    
    **2. Fetching Emails**
    Ask Nexus to:
    - "Show my latest emails"
    - "Check my inbox"
    - "Fetch unread messages"
    
    **3. Analysis**
    Nexus will automatically:
    - Classify priority (High/Medium/Low)
    - Summarize content
    - Suggest a reply
    
    **4. Drafting**
    Ask to:
    - "Draft a reply to the email from [Sender]"
    - "Compose a new email to [Email Address]"
    """)
    
    st.divider()
    st.subheader("Quick Actions")
    if st.button("📥 Check Inbox"):
        st.session_state.email_query = "Fetch and analyze my latest 10 emails"
    if st.button("⚡ High Priority Only"):
        st.session_state.email_query = "Find any high priority emails that need my attention"

# MAIN UI
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("✉️ Email Command Center")
    query = st.text_input("Enter your email instruction:", 
                         value=st.session_state.get("email_query", ""),
                         placeholder="e.g., 'Summarize my latest emails' or 'Draft a reply to David'")
    
    if st.button("Execute Task", type="primary"):
        if query:
            with st.spinner("Agent accessing Gmail and analyzing..."):
                try:
                    # We use the standard chat endpoint but it will route to Email Agent
                    response = requests.post(
                        f"{API_URL}/chat/",
                        json={"session_id": f"email_{uuid.uuid4().hex[:6]}", "message": query},
                        timeout=120
                    )
                    response.raise_for_status()
                    result = response.json()
                    
                    st.success("Task Completed!")
                    st.markdown("### Agent Response")
                    st.markdown(result.get("response", ""))
                    
                    # Display structured email data if returned
                    if "data" in result and "emails" in result["data"]:
                        st.divider()
                        st.markdown("### 📥 Recent Emails")
                        for email in result["data"]["emails"]:
                            with st.expander(f"{email['subject']} (from: {email['sender']})"):
                                st.write(f"**Date:** {email['date']}")
                                st.write(f"**Priority:** {email['priority'].upper()}")
                                st.write(f"**AI Summary:** {email['ai_summary']}")
                                st.write(f"**Suggested Reply:**")
                                st.code(email['suggested_reply'])
                                st.write("**Snippet:**")
                                st.info(email['snippet'])
                
                except Exception as e:
                    st.error(f"Failed to execute email task: {str(e)}")
        else:
            st.warning("Please enter a command.")

with col2:
    st.subheader("💡 Tips")
    st.write("Nexus can handle multiple email accounts if configured, but defaults to your primary Gmail.")
    st.warning("⚠️ Never share your OAuth refresh tokens or client secrets.")
    
    st.markdown("### Common Tasks")
    tasks = [
        "Find emails about 'Project X'",
        "Summarize the thread with HR",
        "Draft a professional rejection email",
        "Set up a reply to the invite from Google"
    ]
    for t in tasks:
        st.write(f"- {t}")
