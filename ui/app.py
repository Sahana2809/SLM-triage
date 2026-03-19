# ui/app.py
"""
Streamlit UI for SLM-Triage System

Features:
- Chat interface
- Sidebar with system status, triage metadata, PII trace
- Full state visible for debugging/audit
"""

import sys
import os
import streamlit as st

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from workflow_langgraph import SLMTriageWorkflowLG


# ==================================================
# Page Config
# ==================================================
st.set_page_config(page_title="HR SLM-Triage", layout="wide")
st.title("HR SLM-Triage System")
st.markdown("### Intelligent HR Query Routing & Response")


# ==================================================
# Initialize Workflow
# ==================================================
@st.cache_resource
def load_workflow():
    return SLMTriageWorkflowLG()


if "workflow" not in st.session_state:
    try:
        st.session_state.workflow = load_workflow()
    except Exception as e:
        st.error(f"Failed to load workflow: {e}")
        st.session_state.workflow = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Leave workflow context (scoped, cleared on completion)
if "leave_context" not in st.session_state:
    st.session_state.leave_context = None

# Ticket workflow context
if "ticket_context" not in st.session_state:
    st.session_state.ticket_context = None

# Email workflow context
if "email_context" not in st.session_state:
    st.session_state.email_context = None


# ==================================================
# Sidebar: Status + Metrics + Trace
# ==================================================
with st.sidebar:
    st.header("System Status")
    
    if st.session_state.workflow:
        st.success("System Online")
    else:
        st.error("System Offline")

    st.info("Models: TinyBERT (Admin), TinyLlama (Comm), Phi-3 (Analyst)")

    st.markdown("---")
    st.markdown("### Architecture")
    st.markdown("- PII Redaction: Regex + NER")
    st.markdown("- Triage: TinyBERT multi-class")
    st.markdown("- Router: Complexity-based")
    st.markdown("- Orchestrator: LangGraph")

    st.markdown("---")
    st.markdown("### Latest Decision")

    # Get last assistant message
    last_assistant = next(
        (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"),
        None
    )

    if last_assistant:
        triage = last_assistant.get("triage", {}) or {}
        st.metric("Intent", triage.get("intent", "Unknown"))
        st.metric("Confidence", f"{triage.get('confidence', 0):.2f}")
        st.metric("Complexity", triage.get("complexity", "Unknown"))
        st.metric("Selected Model", last_assistant.get("selected_model", "Unknown"))

        # PII Trace
        pii_trace = last_assistant.get("pii_trace", {})
        if pii_trace:
            with st.expander("PII Redactions"):
                for tag, vals in pii_trace.items():
                    if vals:
                        st.write(f"**{tag}**: {', '.join(vals)}")

        # Full Trace
        full_result = last_assistant.get("full_result", {})
        if full_result:
            with st.expander("Full System Trace"):
                st.json(full_result)
    else:
        st.info("No triage decisions yet.")


# ==================================================
# Chat Interface
# ==================================================
st.subheader("Ask your HR assistant")

# Render message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle user input
user_input = st.chat_input("Ask about leave, policies, benefits...")

if user_input and st.session_state.workflow:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    with st.chat_message("user"):
        st.markdown(user_input)

    # Process query
    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            try:
                # Pass contexts for multi-turn workflows
                result = st.session_state.workflow.process_query(
                    user_input,
                    leave_context=st.session_state.leave_context,
                    ticket_context=st.session_state.ticket_context,
                    email_context=st.session_state.email_context
                )
                response = result.get("response", "No response generated.")
                
                # Update leave context for next turn
                if result.get("leave_workflow_active"):
                    st.session_state.leave_context = result.get("leave_context")
                else:
                    # Clear context when workflow completes
                    st.session_state.leave_context = None

                # Update ticket context for next turn
                if result.get("ticket_workflow_active"):
                    st.session_state.ticket_context = result.get("ticket_context")
                else:
                    st.session_state.ticket_context = None
                    
                # Update email context for next turn
                if result.get("email_workflow_active"):
                    st.session_state.email_context = result.get("email_context")
                else:
                    st.session_state.email_context = None
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "triage": result.get("triage_metadata", {}),
                    "pii_trace": result.get("pii_trace", {}),
                    "selected_model": result.get("selected_model", "Unknown"),
                    "full_result": result,
                })
                
                st.markdown(response)

            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                st.session_state.leave_context = None  # Clear on error
                st.session_state.ticket_context = None
                st.session_state.email_context = None
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                    "triage": {},
                    "pii_trace": {},
                    "selected_model": "Error",
                    "full_result": {},
                })
