"""
EmailApprovalHandler: Deterministic FSM for email approval.

Handles the flow:
1. Workflow generates draft -> Sets context -> Shows user
2. User responds (Yes/No)
3. Handler processes response -> Returns Approved/Cancelled/Pending
"""

import re
import logging
from typing import Optional, Tuple, Dict, Any
from enum import Enum
from dataclasses import dataclass, asdict

class EmailState(str, Enum):
    IDLE = "idle"
    AWAITING_APPROVAL = "awaiting_approval"
    AWAITING_ID = "awaiting_id"
    APPROVED = "approved"
    CANCELLED = "cancelled"

@dataclass
class EmailContext:
    state: EmailState = EmailState.IDLE
    department: str = ""
    draft_subject: str = ""
    draft_body: str = ""
    employee_id: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmailContext":
        state_val = data.get("state", EmailState.IDLE)
        if isinstance(state_val, str):
            try:
                state_val = EmailState(state_val)
            except ValueError:
                state_val = EmailState.IDLE
                
        return cls(
            state=state_val,
            department=data.get("department", ""),
            draft_subject=data.get("draft_subject", ""),
            draft_body=data.get("draft_body", ""),
            employee_id=data.get("employee_id", "")
        )

class EmailApprovalHandler:
    """
    Deterministic state machine for email approval.
    """
    
    APPROVE_PATTERN = re.compile(r"^(yes|approve|send|confirm|okay|ok|sure|proceed)", re.IGNORECASE)
    CANCEL_PATTERN = re.compile(r"^(no|cancel|stop|abort|decline|reject|don't)", re.IGNORECASE)
    # Employee ID pattern: EMP followed by 3 digits (e.g., EMP123)
    EMP_ID_PATTERN = re.compile(r"EMP\d{3}", re.IGNORECASE)
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def process_input(
        self,
        user_input: str,
        context: EmailContext
    ) -> Tuple[str, EmailContext, bool]:
        """
        Process user input approval.
        
        Returns:
            (response_text, updated_context, is_complete)
        """
        
        if context.state == EmailState.AWAITING_APPROVAL:
            if self.CANCEL_PATTERN.match(user_input):
                context.state = EmailState.CANCELLED
                return "Email cancelled.", context, True

            # Check if user provided ID directly (e.g., "Yes, EMP001" or just "EMP001")
            id_match = self.EMP_ID_PATTERN.search(user_input)
            if id_match:
                context.employee_id = id_match.group(0).upper()
                context.state = EmailState.APPROVED
                return "ID confirmed. Sending email...", context, True

            if self.APPROVE_PATTERN.match(user_input):
                # Approved, but need ID -> Transition
                context.state = EmailState.AWAITING_ID
                return "Please provide your Employee ID (e.g., EMP001) to confirm sending.", context, False
            
            else:
                return (
                    "Please respond with 'Yes' to proceed (you'll need your Employee ID) or 'No' to cancel.",
                    context,
                    False
                )
        
        if context.state == EmailState.AWAITING_ID:
            if self.CANCEL_PATTERN.match(user_input):
                context.state = EmailState.CANCELLED
                return "Email cancelled.", context, True
                
            id_match = self.EMP_ID_PATTERN.search(user_input)
            if id_match:
                context.employee_id = id_match.group(0).upper()
                context.state = EmailState.APPROVED
                return "ID confirmed. Sending email...", context, True
            else:
                return "Invalid Employee ID format. Please use EMPxxx (e.g. EMP001) or say Cancel.", context, False
        
        return "System Error: Invalid Email State", context, True
