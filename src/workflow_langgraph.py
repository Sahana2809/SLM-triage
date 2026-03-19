# src/workflow_langgraph.py
"""
LangGraph Orchestration - DETERMINISTIC DAG EXECUTOR ONLY.

Properties:
- Linear graph (no loops, no retries, no fallbacks)
- One inference node
- Always terminates
- All branching logic lives in Router, not here

Nodes (fixed order):
1. pii_node
2. admin_gate_node
3. triage_node
4. inference_node
5. END
"""

import logging
import os
from typing import Dict, Any, TypedDict, Optional

from langgraph.graph import StateGraph, END

from components.pii import PIIRedactor
from components.triage import TriageClassifier
from components.router import Router, Decision
from components.admin_intent import AdminIntentClassifier
from components.leave_handler import LeaveConversationHandler, LeaveContext
from components.ticket_manager import TicketManager
from components.ticket_handler import TicketConversationHandler, TicketContext
from components.mailer_service import MailerService
from components.email_approval_handler import EmailApprovalHandler, EmailContext, EmailState


# ==================================================
# Workflow State Contract (Audit & Debug)
# ==================================================
class WorkflowState(TypedDict, total=False):
    original_query: str
    redacted_query: str
    pii_trace: Dict[str, Any]

    admin_intent: str
    admin_confidence: float

    triage_metadata: Dict[str, Any]
    # Contains: intent, confidence, complexity, requires_retrieval

    selected_model: str
    decision_reason: str
    use_case: Optional[str]

    response: str
    
    # Leave workflow context
    leave_context: Optional[Dict[str, Any]]
    leave_workflow_active: bool
    
    # Ticket workflow context
    ticket_context: Optional[Dict[str, Any]]
    ticket_workflow_active: bool
    
    # Email workflow context
    email_context: Optional[Dict[str, Any]]
    email_workflow_active: bool


# ==================================================
# Main Workflow
# ==================================================
class SLMTriageWorkflowLG:
    """
    LangGraph-powered HR SLM workflow.
    Deterministic, auditable, Streamlit-safe.
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.pii = PIIRedactor()
        self.triage = TriageClassifier()
        self.router = Router()

        # Admin classifier
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..")
        )
        admin_checkpoint_path = os.path.join(
            project_root, "models", "tinybert_admin_coarse_intent", "checkpoint-222"
        )
        
        self.admin_classifier = AdminIntentClassifier(
            model_checkpoint_path=admin_checkpoint_path,
            device="cpu",
        )
        
        # Leave conversation handler (deterministic FSM)
        self.leave_handler = LeaveConversationHandler()
        
        # Ticket conversation handler (deterministic FSM)
        self.ticket_handler = TicketConversationHandler()
        
        # Email approval handler
        self.email_handler = EmailApprovalHandler()
        
        # Ticket Manager (System Authority)
        self.ticket_manager = TicketManager()
        
        # Mailer Service (System Authority)
        self.mailer_service = MailerService()

        # Warm-load Communicator to avoid first-turn crash
        try:
            self.router.get_model("Communicator")
        except Exception as e:
            self.logger.warning(f"Communicator warm-load failed: {e}")

        # Build the graph
        self.app = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph DAG."""
        graph = StateGraph(WorkflowState)

        # Node 1: PII Redaction
        def pii_node(state: WorkflowState) -> WorkflowState:
            out = self.pii.redact(state["original_query"])
            state["redacted_query"] = out["text"]
            state["pii_trace"] = out.get("pii_trace", {})
            return state

        # Node 2: Admin Intent Gate
        def admin_gate_node(state: WorkflowState) -> WorkflowState:
            text = state.get("redacted_query") or state["original_query"]
            out = self.admin_classifier.predict(text)
            state["admin_intent"] = out["intent"]
            state["admin_confidence"] = out["confidence"]
            return state

        # Node 3: Triage Classification
        def triage_node(state: WorkflowState) -> WorkflowState:
            text = state.get("redacted_query") or state["original_query"]
            triage = self.triage.predict(text)
            triage["query"] = text
            triage["admin_intent"] = state.get("admin_intent")
            triage["admin_confidence"] = state.get("admin_confidence")
            state["triage_metadata"] = triage
            return state

        # Node 4: Inference (terminal)
        def inference_node(state: WorkflowState) -> WorkflowState:
            # CRITICAL: Check for active LEAVE workflow BEFORE routing
            leave_ctx_dict = state.get("leave_context")
            if leave_ctx_dict and leave_ctx_dict.get("state") != "idle":
                # Continue existing leave workflow
                leave_ctx = LeaveContext.from_dict(leave_ctx_dict)
                response, leave_ctx, is_complete = self.leave_handler.process_input(
                    state["redacted_query"], leave_ctx
                )
                if response is None: response = "Please say 'I want to request leave'."
                
                state["leave_context"] = leave_ctx.to_dict()
                state["leave_workflow_active"] = not is_complete
                state["selected_model"] = "Administrator"
                state["decision_reason"] = "leave_workflow_continuation"
                state["use_case"] = "leave_request"
                state["response"] = response
                return state
                
            # CRITICAL: Check for active TICKET workflow BEFORE routing
            ticket_ctx_dict = state.get("ticket_context")
            if ticket_ctx_dict and ticket_ctx_dict.get("state") != "idle":
                # Continue existing ticket workflow
                ticket_ctx = TicketContext.from_dict(ticket_ctx_dict)
                response, ticket_ctx, is_complete = self.ticket_handler.process_input(
                    state["redacted_query"], ticket_ctx
                )
                
                state["ticket_context"] = ticket_ctx.to_dict()
                state["ticket_workflow_active"] = not is_complete
                state["selected_model"] = "Administrator"
                state["decision_reason"] = "ticket_workflow_continuation"
                state["use_case"] = "ticket_routing"
                state["response"] = response
                return state


            # CRITICAL: Check for active EMAIL workflow BEFORE routing
            email_ctx_dict = state.get("email_context")
            if email_ctx_dict and email_ctx_dict.get("state") != "idle":
                # Continue email approval flow
                email_ctx = EmailContext.from_dict(email_ctx_dict)
                response, email_ctx, is_complete = self.email_handler.process_input(
                    state["redacted_query"], email_ctx
                )
                
                # If Approved, Execute Send
                if email_ctx.state == EmailState.APPROVED:
                    # Administrator Authorization
                    admin_model = self.router.get_model("Administrator")
                    # Heuristic: pass target dept from context
                    auth_response = admin_model.generate(
                        f"Authorize sending email to {email_ctx.department}", 
                        {"use_case": "email_sending", "target_dept": email_ctx.department}
                    )
                    
                    if "SEND_EMAIL" in auth_response:
                        # Execution
                        result = self.mailer_service.send_email(
                            department=email_ctx.department,
                            subject=email_ctx.draft_subject,
                            body=email_ctx.draft_body,
                            employee_id=email_ctx.employee_id or "Unknown"
                        )
                        if result["success"]:
                            response = f"Email sent successfully to {email_ctx.department}. ID: {result['email_id']}"
                            is_complete = True # Ensure clearing
                            email_ctx.state = EmailState.IDLE
                        else:
                            response = f"Failed to send email: {result.get('error')}"
                    else:
                        response = "Authorization denied by Administrator."
                        is_complete = True
                
                state["email_context"] = email_ctx.to_dict()
                state["email_workflow_active"] = not is_complete
                state["selected_model"] = "Administrator" # Technically Admin authorizes
                state["decision_reason"] = "email_workflow_continuation"
                state["use_case"] = "email_sending"
                state["response"] = response
                return state

            # Normal routing for non-active flows
            triage = state["triage_metadata"]
            decision: Decision = self.router.decide(triage)

            model = self.router.get_model(decision.selected)

            context = {
                "use_case": decision.use_case,
                "tone": "formal",
                "decision_reason": decision.reason,
            }

            response = model.generate(
                prompt=state["redacted_query"],
                context=context,
            )

            # Handle leave workflow authorization (new workflow start)
            if response == "__LEAVE_WORKFLOW_AUTHORIZED__":
                leave_ctx = LeaveContext()
                
                # Process through FSM
                response, leave_ctx, is_complete = self.leave_handler.process_input(
                    state["redacted_query"],
                    leave_ctx
                )
                
                if response is None:
                    response = "I can help with leave requests. Please say 'I want to request leave'."
                
                state["leave_context"] = leave_ctx.to_dict()
                state["leave_workflow_active"] = not is_complete

            # Handle Balance Inquiry (JSON Action)
            elif response.startswith('{"action":'):
                import json
                try:
                    action_data = json.loads(response)
                    action = action_data.get("action")
                    
                    if action == "CHECK_BALANCE":
                        emp_id = action_data.get("employee_id")
                        balance = self.leave_handler.manager.get_balance(emp_id)
                        
                        if balance:
                            response = (
                                f"Leave balance for {emp_id}:\n"
                                f"- Sick Leave: {balance['sick_leave']}\n"
                                f"- Casual Leave: {balance['casual_leave']}\n"
                                f"- Vacation Leave: {balance['vacation_leave']}"
                            )
                        else:
                            response = f"Employee {emp_id} not found."
                            
                    elif action == "ASK_ID":
                        response = "Please provide your Employee ID (e.g., EMP001) to check leave balance."
                        
                    elif action == "START_TICKET_FLOW":
                        department = action_data.get("department")
                        
                        # Initialize ticket context
                        ticket_ctx = TicketContext()
                        
                        # Process first turn (check for ID in initial message)
                        response, ticket_ctx, is_complete = self.ticket_handler.process_input(
                            state["redacted_query"],
                            ticket_ctx,
                            department=department
                        )
                        
                        state["ticket_context"] = ticket_ctx.to_dict()
                        state["ticket_workflow_active"] = not is_complete

                except Exception as e:
                    # Fallback if JSON parsing fails
                    pass # Continue to use original response or set error

            # Handle Email Draft creation (Start of Workflow)
            if decision.use_case == "email_draft":
                # Helper to extract department from text because Communicator draft contains it
                # Simplified: Parse "Dear X Team" or use router heuristic
                draft_text = response
                dept = "HR" # Default
                if "Dear" in draft_text and "Team" in draft_text:
                    try:
                        dept = draft_text.split("Dear")[1].split("Team")[0].strip()
                    except:
                        pass
                
                # Create context
                email_ctx = EmailContext(
                    state=EmailState.AWAITING_APPROVAL,
                    department=dept,
                    draft_subject=draft_text.split("\n")[0].replace("Subject:", "").strip(),
                    draft_body=draft_text
                )
                
                state["email_context"] = email_ctx.to_dict()
                state["email_workflow_active"] = True
                response = f"Here is a draft email for {dept}:\n\n---\n{draft_text}\n---\n\nDo you want to send this? (Yes/No)"
                
            state["selected_model"] = decision.selected
            state["decision_reason"] = decision.reason
            state["use_case"] = decision.use_case
            state["response"] = response
            return state

        # Build graph
        graph.add_node("pii", pii_node)
        graph.add_node("admin_gate", admin_gate_node)
        graph.add_node("triage", triage_node)
        graph.add_node("inference", inference_node)

        graph.set_entry_point("pii")
        graph.add_edge("pii", "admin_gate")
        graph.add_edge("admin_gate", "triage")
        graph.add_edge("triage", "inference")
        graph.add_edge("inference", END)

        return graph.compile()

    def process_query(
        self,
        query: str,
        history: Optional[str] = None,
        leave_context: Optional[Dict[str, Any]] = None,
        ticket_context: Optional[Dict[str, Any]] = None,
        email_context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Public API for UI.
        Returns the FULL state for transparency/debugging.
        
        Args:
            query: User's input
            history: Optional conversation history (unused)
            leave_context: Optional leave FSM context for multi-turn
            ticket_context: Optional ticket FSM context
            email_context: Optional email FSM context
        """
        state = {"original_query": query}
        if leave_context:
            state["leave_context"] = leave_context
        if ticket_context:
            state["ticket_context"] = ticket_context
        if email_context:
            state["email_context"] = email_context
        final_state: Dict[str, Any] = self.app.invoke(state)

        return {
            "response": final_state.get("response", ""),
            "triage_metadata": final_state.get("triage_metadata", {}),
            "pii_trace": final_state.get("pii_trace", {}),
            "selected_model": final_state.get("selected_model", "Unknown"),
            "decision_reason": final_state.get("decision_reason"),
            "use_case": final_state.get("use_case"),
            "leave_context": final_state.get("leave_context"),
            "leave_workflow_active": final_state.get("leave_workflow_active", False),
            "ticket_context": final_state.get("ticket_context"),
            "ticket_workflow_active": final_state.get("ticket_workflow_active", False),
            "email_context": final_state.get("email_context"),
            "email_workflow_active": final_state.get("email_workflow_active", False),
            "full_state": final_state,
        }
