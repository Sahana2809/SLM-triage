# components/router.py
"""
Deterministic Router - SINGLE AUTHORITY for model selection.

Priority Rules:
1. If query contains "draft" or "email" → Communicator (use_case="email")
2. If admin_confidence ≥ 0.30 → Administrator
3. If triage intent is policy-related → Analyst
4. Else → Communicator (use_case="qa")
"""

import os
from typing import Dict, Any, Optional
from dataclasses import dataclass

from components.models import Administrator, Communicator, Analyst


@dataclass
class Decision:
    """Router output contract."""
    selected: str  # "Administrator" | "Communicator" | "Analyst"
    use_case: Optional[str]
    reason: str


class Router:
    """
    Deterministic, terminal router.
    Models are LAZY-LOADED to avoid Streamlit startup crashes.
    """

    ADMIN_CONF_THRESHOLD = 0.30
    
    # Policy-related intents that route to Analyst
    POLICY_INTENTS = {
        "policy_inquiry",
        "grievance_redressal",
        "harassment_report",
        "safety_incident_report",
        "workplace_safety_issue",
    }

    def __init__(self):
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )

        # Model paths
        self.communicator_model_path = os.path.join(
            project_root, "models", "TinyLlama-1.1B-Chat-v1.0"
        )
        self.communicator_lora_path = os.path.join(
            project_root, "models", "tinyllama_hr_lora"
        )
        self.phi3_model_path = os.path.join(
            project_root, "models", "phi3"
        )
        self.vectorstore_dir = os.path.join(
            project_root, "models", "vectorstore"
        )
        self.embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

        # Lazy instances
        self._administrator = Administrator()
        self._communicator = None
        self._analyst = None

    def decide(self, triage_result: Dict[str, Any]) -> Decision:
        """
        Deterministic routing based on triage output.
        Returns exactly one Decision. Terminal.
        """
        query = triage_result.get("query", "").lower()
        admin_conf = triage_result.get("admin_confidence", 0.0)
        triage_intent = triage_result.get("intent", "")

        # Priority 1A: Balance Inquiry (Stateless)
        balance_keywords = [
            "leave balance", "remaining leave", "how many leave", 
            "leaves left", "check leave", "available leave", 
            "sick balance", "casual balance", "my leave",
            "leaves do i have", "how many sick", "how many casual"
        ]
        if any(kw in query for kw in balance_keywords):
            return Decision(
                selected="Administrator",
                use_case="balance_inquiry",
                reason="balance_inquiry_detected"
            )

        # Priority 1B: Leave Request (Stateful)
        request_keywords = [
            "request leave", "apply for leave", "take leave",
            "need leave", "want leave", "leave request",
            "time off", "days off", "vacation request",
            "submit leave"
        ]
        if "leave" in query and any(kw in query for kw in ["request", "apply", "take", "need", "want"]):
             # Stronger check to avoid balance overlap
             return Decision(
                selected="Administrator",
                use_case="leave_request",
                reason="leave_request_detected"
            )
        
        # Fallback for simpler request phrases if not caught above
        if any(kw in query for kw in request_keywords):
             return Decision(
                selected="Administrator",
                use_case="leave_request",
                reason="leave_request_detected"
            )

        # Priority 3: Ticket / Issue Routing
        # Simple heuristic classifier (simulating TinyBERT department classifier for prototype)
        # In production this would be: self.ticket_classifier.predict(query)
        ticket_keywords = [
            "not working", "error", "issue", "fail", "broken", "help with", "problem", "bug", "access",
            "incorrectly", "wrong", "missing", "failed", "unable to", "support"
        ]
        
        dept_keywords = {
            "engineering": ["vpn", "wifi", "laptop", "code", "server", "login", "password", "access", "jira", "git"],
            "finance": ["salary", "payroll", "tax", "reimbursement", "claim", "expense"],
            "hr": ["harassment", "grievance", "policy", "benefit", "insurance", "onboarding"],
            "marketing": ["social media", "brand", "website content", "campaign", "newsletter"],
            "sales": ["client", "commission", "deal", "crm", "salesforce", "lead"],
            "operations": ["office", "building", "key", "card", "desk", "chair"]
        }
        
        lower_query = query.lower()
        if any(kw in lower_query for kw in ticket_keywords) or "ticket" in lower_query:
            # Determine Department
            target_dept = "operations" # Default
            for dept, keywords in dept_keywords.items():
                if any(kw in lower_query for kw in keywords):
                    target_dept = dept
                    break
            
            # Pass department in metadata/reason to model
            return Decision(
                selected="Administrator",
                use_case="ticket_routing",
                reason=f"ticket_detected:{target_dept}"
            )
            
        # Priority 2: Explicit drafting request
        if "draft" in query or "email" in query or "mail" in query:
            return Decision(
                selected="Communicator",
                use_case="email_draft",
                reason="explicit_drafting_request"
            )

        # Priority 2: Admin intent gate
        if admin_conf >= self.ADMIN_CONF_THRESHOLD:
            return Decision(
                selected="Administrator",
                use_case=None,
                reason=f"admin_confidence_{admin_conf:.2f}_above_threshold"
            )

        # Priority 3: Keyword-based policy detection (ensures policy questions go to Analyst)
        policy_keywords = ["policy", "policies", "regulation", "compliance", "entitled", "allowed"]
        if any(kw in query for kw in policy_keywords):
            return Decision(
                selected="Analyst",
                use_case=None,
                reason="policy_keyword_detected"
            )

        # Priority 4: Policy-related intents from triage
        if triage_intent in self.POLICY_INTENTS:
            return Decision(
                selected="Analyst",
                use_case=None,
                reason=f"policy_intent_{triage_intent}"
            )

        # Default: General HR communication
        return Decision(
            selected="Communicator",
            use_case="qa",
            reason="default_general_inquiry"
        )

    def get_model(self, name: str):
        """
        Lazy-load and return the selected model.
        """
        if name == "Administrator":
            return self._administrator

        if name == "Communicator":
            if self._communicator is None:
                self._communicator = Communicator(
                    model_path=self.communicator_model_path,
                    lora_path=self.communicator_lora_path,
                    device="cuda"
                )
            return self._communicator

        if name == "Analyst":
            if self._analyst is None:
                self._analyst = Analyst(
                    phi3_model_path=self.phi3_model_path,
                    embedding_model_name=self.embedding_model_name,
                    vectorstore_dir=self.vectorstore_dir,
                    device="cuda"
                )
            return self._analyst

        raise ValueError(f"Unknown model: {name}")
