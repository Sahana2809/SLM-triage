# components/leave_handler.py
"""
Leave Conversation Handler - Deterministic Multi-Turn State Machine

States:
- IDLE: No active leave request
- AWAITING_EMPLOYEE_ID: Waiting for employee ID input
- AWAITING_LEAVE_DETAILS: Waiting for leave type and days
- CONFIRMING: Waiting for user confirmation
- COMPLETED: Request processed

Rules:
- Fixed prompts only (from policy file)
- Regex-based parsing
- No LLM calls
- Stateless outside session context
"""

import re
import logging
from enum import Enum
from typing import Dict, Any, Tuple
from dataclasses import dataclass, field

from components.leave_manager import LeaveManager


class LeaveState(Enum):
    """FSM states for leave request conversation."""
    IDLE = "idle"
    AWAITING_EMPLOYEE_ID = "awaiting_employee_id"
    AWAITING_LEAVE_DETAILS = "awaiting_leave_details"
    CONFIRMING = "confirming"
    COMPLETED = "completed"


@dataclass
class LeaveContext:
    """Session context for leave request."""
    state: LeaveState = LeaveState.IDLE
    employee_id: str = None
    employee_name: str = None
    leave_type: str = None
    days: int = None
    
    def reset(self):
        """Reset context to initial state."""
        self.state = LeaveState.IDLE
        self.employee_id = None
        self.employee_name = None
        self.leave_type = None
        self.days = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for session storage."""
        return {
            "state": self.state.value,
            "employee_id": self.employee_id,
            "employee_name": self.employee_name,
            "leave_type": self.leave_type,
            "days": self.days
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LeaveContext":
        """Create from dict (session restore)."""
        ctx = cls()
        ctx.state = LeaveState(data.get("state", "idle"))
        ctx.employee_id = data.get("employee_id")
        ctx.employee_name = data.get("employee_name")
        ctx.leave_type = data.get("leave_type")
        ctx.days = data.get("days")
        return ctx


class LeaveConversationHandler:
    """
    Deterministic state machine for leave request conversations.
    
    No LLM calls - uses fixed prompts and regex parsing.
    Fully testable and auditable.
    """

    # Regex patterns for parsing
    EMPLOYEE_ID_PATTERN = re.compile(r"EMP\d{3}", re.IGNORECASE)
    LEAVE_TYPE_PATTERN = re.compile(r"(sick|casual|vacation)", re.IGNORECASE)
    DAYS_PATTERN = re.compile(r"(\d+)\s*(?:day|days)?", re.IGNORECASE)
    YES_PATTERN = re.compile(r"^(yes|confirm|approved?|go ahead|submit)", re.IGNORECASE)
    NO_PATTERN = re.compile(r"^(no|cancel|reject|decline|abort|stop)", re.IGNORECASE)

    def __init__(self, leave_manager: LeaveManager = None):
        self.logger = logging.getLogger(__name__)
        self.manager = leave_manager or LeaveManager()
        self.logger.info("LeaveConversationHandler initialized.")

    def is_leave_request(self, text: str) -> bool:
        """
        Check if text is a leave request initiation.
        Used by router to detect leave intent.
        """
        text_lower = text.lower()
        leave_keywords = [
            "request leave", "apply for leave", "take leave",
            "need leave", "want leave", "leave request",
            "time off", "days off", "vacation request"
        ]
        return any(kw in text_lower for kw in leave_keywords)

    def is_balance_inquiry(self, text: str) -> bool:
        """Check if text is a leave balance inquiry."""
        text_lower = text.lower()
        balance_keywords = [
            "leave balance", "remaining leave", "how many leave",
            "leaves left", "check leave", "available leave"
        ]
        return any(kw in text_lower for kw in balance_keywords)

    def process_input(
        self,
        user_input: str,
        context: LeaveContext
    ) -> Tuple[str, LeaveContext, bool]:
        """
        Process user input based on current state.
        
        Args:
            user_input: User's message
            context: Current conversation context
            
        Returns:
            Tuple of (response, updated_context, is_complete)
        """
        user_input = user_input.strip()
        
        # Check for cancel at any state
        if self.NO_PATTERN.match(user_input) and context.state != LeaveState.IDLE:
            context.reset()
            return (
                self.manager.get_response_template("request_cancelled") or 
                "Leave request cancelled.",
                context,
                True
            )

        # State machine transitions
        if context.state == LeaveState.IDLE:
            return self._handle_idle(user_input, context)
        
        elif context.state == LeaveState.AWAITING_EMPLOYEE_ID:
            return self._handle_awaiting_employee_id(user_input, context)
        
        elif context.state == LeaveState.AWAITING_LEAVE_DETAILS:
            return self._handle_awaiting_leave_details(user_input, context)
        
        elif context.state == LeaveState.CONFIRMING:
            return self._handle_confirming(user_input, context)
        
        elif context.state == LeaveState.COMPLETED:
            context.reset()
            return self._handle_idle(user_input, context)
        
        # Default: reset and restart
        context.reset()
        return self._handle_idle(user_input, context)

    def _handle_idle(
        self,
        user_input: str,
        context: LeaveContext
    ) -> Tuple[str, LeaveContext, bool]:
        """Handle IDLE state - start leave request or balance inquiry."""
        
        # Check for balance inquiry
        if self.is_balance_inquiry(user_input):
            # Try to extract employee ID from input
            id_match = self.EMPLOYEE_ID_PATTERN.search(user_input)
            if id_match:
                emp_id = id_match.group().upper()
                balance = self.manager.get_balance(emp_id)
                if balance:
                    response = (
                        f"Leave balance for {emp_id}:\n"
                        f"- Sick leave: {balance['sick_leave']} days\n"
                        f"- Casual leave: {balance['casual_leave']} days\n"
                        f"- Vacation leave: {balance['vacation_leave']} days"
                    )
                    return response, context, True
                else:
                    return "Employee ID not found. Please check and try again.", context, True
            else:
                # Need to ask for employee ID for balance
                context.state = LeaveState.AWAITING_EMPLOYEE_ID
                return (
                    self.manager.get_response_template("request_employee_id") or
                    "Please enter your Employee ID:",
                    context,
                    False
                )
        
        # Check for leave request
        if self.is_leave_request(user_input):
            context.state = LeaveState.AWAITING_EMPLOYEE_ID
            return (
                self.manager.get_response_template("request_employee_id") or
                "Please enter your Employee ID:",
                context,
                False
            )
        
        # Not a leave-related request
        return None, context, True

    def _handle_awaiting_employee_id(
        self,
        user_input: str,
        context: LeaveContext
    ) -> Tuple[str, LeaveContext, bool]:
        """Handle AWAITING_EMPLOYEE_ID state."""
        
        # Try to extract employee ID
        id_match = self.EMPLOYEE_ID_PATTERN.search(user_input)
        
        if not id_match:
            return (
                "Invalid Employee ID format. Please enter ID like EMP001:",
                context,
                False
            )
        
        emp_id = id_match.group().upper()
        employee = self.manager.get_employee(emp_id)
        
        if not employee:
            return (
                f"Employee ID {emp_id} not found. Please check and try again:",
                context,
                False
            )
        
        # Valid employee - save and move to next state
        context.employee_id = emp_id
        context.employee_name = employee.get("name", "Unknown")
        context.state = LeaveState.AWAITING_LEAVE_DETAILS
        
        return (
            self.manager.get_response_template("request_leave_details") or
            "Please specify leave type (sick/casual/vacation) and number of days:",
            context,
            False
        )

    def _handle_awaiting_leave_details(
        self,
        user_input: str,
        context: LeaveContext
    ) -> Tuple[str, LeaveContext, bool]:
        """Handle AWAITING_LEAVE_DETAILS state."""
        
        # Extract leave type
        type_match = self.LEAVE_TYPE_PATTERN.search(user_input)
        if not type_match:
            return (
                "Please specify leave type: sick, casual, or vacation:",
                context,
                False
            )
        
        leave_type = type_match.group().lower()
        
        # Extract days
        days_match = self.DAYS_PATTERN.search(user_input)
        if not days_match:
            # Default to 1 day if not specified
            days = 1
        else:
            days = int(days_match.group(1))
        
        if days < 1:
            return "Please specify at least 1 day:", context, False
        
        # Validate the request
        is_valid, validation_msg = self.manager.validate_leave_request(
            context.employee_id, leave_type, days
        )
        
        if not is_valid:
            context.reset()
            return validation_msg, context, True
        
        # Save details and move to confirmation
        context.leave_type = leave_type
        context.days = days
        context.state = LeaveState.CONFIRMING
        
        confirm_template = self.manager.get_response_template("confirm_request")
        if confirm_template:
            response = confirm_template.format(
                leave_type=leave_type,
                days=days,
                employee_name=context.employee_name,
                employee_id=context.employee_id
            )
        else:
            response = (
                f"Confirm: {leave_type} leave for {days} day(s). "
                f"Employee: {context.employee_name} ({context.employee_id}). "
                f"Type 'yes' to confirm or 'no' to cancel."
            )
        
        return response, context, False

    def _handle_confirming(
        self,
        user_input: str,
        context: LeaveContext
    ) -> Tuple[str, LeaveContext, bool]:
        """Handle CONFIRMING state."""
        
        if self.YES_PATTERN.match(user_input):
            # Process the leave request
            success, msg, remaining = self.manager.approve_leave(
                context.employee_id,
                context.leave_type,
                context.days
            )
            
            context.state = LeaveState.COMPLETED
            context.reset()
            return msg, context, True
        
        elif self.NO_PATTERN.match(user_input):
            context.reset()
            return (
                self.manager.get_response_template("request_cancelled") or
                "Leave request cancelled.",
                context,
                True
            )
        
        else:
            return (
                "Please type 'yes' to confirm or 'no' to cancel:",
                context,
                False
            )

    def handle_balance_inquiry(self, employee_id: str) -> str:
        """Direct balance inquiry without FSM."""
        balance = self.manager.get_balance(employee_id)
        if not balance:
            return f"Employee ID {employee_id} not found."
        
        return (
            f"Leave balance for {employee_id}:\n"
            f"- Sick leave: {balance['sick_leave']} days\n"
            f"- Casual leave: {balance['casual_leave']} days\n"
            f"- Vacation leave: {balance['vacation_leave']} days"
        )
