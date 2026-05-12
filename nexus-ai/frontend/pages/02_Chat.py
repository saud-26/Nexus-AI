import streamlit as st
import requests
import uuid

API_URL = "http://localhost:8000/api/v1"

st.set_page_config(page_title="Chat | NEXUS AI", page_icon="💬", layout="wide")

st.title("💬 NEXUS Orchestrator")

# Initialize session state for chat history
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask Nexus AI to analyze data, search the web, or run automations..."):
    # Add user message to state and UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call backend API
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("Thinking...")
        
        try:
            response = requests.post(
                f"{API_URL}/chat/",
                json={"session_id": st.session_state.session_id, "message": prompt},
                timeout=120  # Long timeout for complex agent tasks
            )
            response.raise_for_status()
            result = response.json()
            
            reply = result.get("response", "No response generated.")
            
            # Show the reply
            message_placeholder.markdown(reply)
            
            # If there's an executed action, show it as an expander
            if result.get("executed_action"):
                with st.expander("Action Details"):
                    st.json(result["executed_action"])
                    
            st.session_state.messages.append({"role": "assistant", "content": reply})
            
        except requests.exceptions.RequestException as e:
            error_msg = f"Error connecting to Nexus backend: {str(e)}"
            message_placeholder.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
