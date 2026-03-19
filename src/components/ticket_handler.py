"""
TicketConversationHandler: Deterministic FSM for interactive ticket routing.

Handles the flow:
1. Receive ticket request -> Check for Employee ID
2. If ID present -> Route immediately
3. If ID missing -> Transition to AWAITING_ID -> Store message -> Ask user
4. Receive ID -> Route stored message
"""

import re
import logging
from typing import Optional, Tuple, Dict, Any
from enum import Enum
from dataclasses import dataclass, field, asdict

from components.ticket_manager import TicketManager

class TicketState(str, Enum):
    IDLE = "idle"
    AWAITING_EMPLOYEE_ID = "awaiting_employee_id"
    COMPLETED = "completed"

@dataclass
class TicketContext:
    state: TicketState = TicketState.IDLE
    message: str = ""
    department: str = ""
    employee_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TicketContext":
        # Handle string to Enum conversion
        state_val = data.get("state", TicketState.IDLE)
        if isinstance(state_val, str):
            try:
                state_val = TicketState(state_val)
            except ValueError:
                state_val = TicketState.IDLE
        
        return cls(
            state=state_val,
            message=data.get("message", ""),
            department=data.get("department", ""),
            employee_id=data.get("employee_id")
        )

class TicketConversationHandler:
    """
    Deterministic state machine for ticket conversations.
    """
    
    EMPLOYEE_ID_PATTERN = re.compile(r"EMP\d{3}", re.IGNORECASE)
    CANCEL_PATTERN = re.compile(r"^(no|cancel|stop|abort)", re.IGNORECASE)
    
    def __init__(self, ticket_manager: TicketManager = None):
        self.logger = logging.getLogger(__name__)
        self.manager = ticket_manager or TicketManager()
        
    def process_input(
        self,
        user_input: str,
        context: TicketContext,
        department: str = None
    ) -> Tuple[str, TicketContext, bool]:
        """
        Process user input based on current state.
        
        Args:
            user_input: The text from the user
            context: The current state context
            department: The detected department (only for new requests)
            
        Returns:
            (response_text, updated_context, is_complete)
        """
        
        # Check cancellation
        if self.CANCEL_PATTERN.match(user_input):
            context.state = TicketState.IDLE
            return "Ticket request cancelled.", context, True
            
        # STATE: IDLE (Start of workflow)
        if context.state == TicketState.IDLE:
            # Check for ID in the INITIAL message
            id_match = self.EMPLOYEE_ID_PATTERN.search(user_input)
            
            if id_match:
                # One-shot: We have everything
                emp_id = id_match.group(0).upper()
                return self._route_ticket(department, user_input, emp_id, context)
            else:
                # ID missing -> Transition to stateful
                context.state = TicketState.AWAITING_EMPLOYEE_ID
                context.message = user_input
                context.department = department or "operations" # Fallback
                return (
                    "Please provide your Employee ID (e.g., EMP001) to submit this ticket.",
                    context,
                    False
                )
        
        # STATE: AWAITING_EMPLOYEE_ID
        elif context.state == TicketState.AWAITING_EMPLOYEE_ID:
            id_match = self.EMPLOYEE_ID_PATTERN.search(user_input)
            
            if id_match:
                emp_id = id_match.group(0).upper()
                return self._route_ticket(context.department, context.message, emp_id, context)
            else:
                return (
                    "I need a valid Employee ID (e.g., EMP001) to proceed. Or type 'cancel' to stop.",
                    context,
                    False
                )
                
        return "System Error: Invalid Ticket State", context, True

    def _route_ticket(self, department: str, message: str, emp_id: str, context: TicketContext) -> Tuple[str, TicketContext, bool]:
        """Helper to route and complete."""
        # Use detected department or default to context
        dept = department or context.department or "operations"
        
        result = self.manager.route_ticket(
            department=dept,
            message=message,
            employee_id=emp_id,
            subject="Interactive Issue Report"
        )
        
        context.state = TicketState.IDLE # Reset
        if result["success"]:
            return (
                f"Your request has been forwarded to the {dept.title()} team. Ticket ID: {result['ticket_id']}",
                context,
                True
            )
        else:
            return (
                f"Failed to submit ticket: {result.get('error', 'Unknown error')}",
                context,
                True
            )
