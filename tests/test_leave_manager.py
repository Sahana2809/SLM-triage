"""
Tests for LeaveManager and LeaveConversationHandler

Tests cover:
- Employee lookup
- Leave balance queries
- Policy validation
- Leave approval/rejection
- FSM state transitions
"""

import os
import sys
import pytest
import tempfile
import shutil

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from components.leave_manager import LeaveManager
from components.leave_handler import LeaveConversationHandler, LeaveContext, LeaveState


# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------
@pytest.fixture
def temp_data_dir():
    """Create temporary directory with test data."""
    tmpdir = tempfile.mkdtemp()
    
    # Create employee CSV
    csv_content = """employee_id,name,department,sick_leave,casual_leave,vacation_leave,total_used,last_updated
EMP001,Test User,Engineering,10,8,15,0,2026-01-01
EMP002,Low Balance,HR,1,0,2,20,2026-01-01
EMP003,No Leave,Finance,0,0,0,25,2026-01-01
"""
    csv_path = os.path.join(tmpdir, "employee_leaves.csv")
    with open(csv_path, "w") as f:
        f.write(csv_content)
    
    # Create policy JSON
    policy = {
        "leave_types": {
            "sick": {
                "column": "sick_leave",
                "max_per_year": 10,
                "max_consecutive_days": 3
            },
            "casual": {
                "column": "casual_leave",
                "max_per_year": 8,
                "max_consecutive_days": 2
            },
            "vacation": {
                "column": "vacation_leave",
                "max_per_year": 15,
                "max_consecutive_days": 10
            }
        },
        "rejection_reasons": {
            "insufficient_balance": "Insufficient {leave_type} leave. Remaining: {remaining}",
            "invalid_employee": "Employee not found.",
            "invalid_leave_type": "Invalid leave type.",
            "exceeds_max_consecutive": "Exceeds max {max_days} days for {leave_type}."
        },
        "response_templates": {
            "request_employee_id": "Enter Employee ID:",
            "request_leave_details": "Enter leave type and days:",
            "confirm_request": "Confirm {leave_type} leave for {days} days?",
            "approval_success": "Approved. {leave_type} leave: {remaining} remaining.",
            "request_cancelled": "Cancelled."
        }
    }
    policy_path = os.path.join(tmpdir, "leave_policy.json")
    import json
    with open(policy_path, "w") as f:
        json.dump(policy, f)
    
    yield tmpdir, csv_path, policy_path
    
    # Cleanup
    shutil.rmtree(tmpdir)


@pytest.fixture
def leave_manager(temp_data_dir):
    """Create LeaveManager with test data."""
    tmpdir, csv_path, policy_path = temp_data_dir
    return LeaveManager(csv_path=csv_path, policy_path=policy_path)


@pytest.fixture
def leave_handler(leave_manager):
    """Create LeaveConversationHandler with test manager."""
    return LeaveConversationHandler(leave_manager=leave_manager)


# -------------------------------------------------------------------
# LeaveManager Tests
# -------------------------------------------------------------------
class TestLeaveManager:
    
    def test_get_employee_exists(self, leave_manager):
        """Test getting existing employee."""
        emp = leave_manager.get_employee("EMP001")
        assert emp is not None
        assert emp["name"] == "Test User"
        assert emp["sick_leave"] == 10
    
    def test_get_employee_not_found(self, leave_manager):
        """Test getting non-existent employee."""
        emp = leave_manager.get_employee("EMP999")
        assert emp is None
    
    def test_get_employee_case_insensitive(self, leave_manager):
        """Test employee ID is case-insensitive."""
        emp = leave_manager.get_employee("emp001")
        assert emp is not None
        assert emp["employee_id"] == "EMP001"
    
    def test_get_balance(self, leave_manager):
        """Test getting leave balance."""
        balance = leave_manager.get_balance("EMP001")
        assert balance["sick_leave"] == 10
        assert balance["casual_leave"] == 8
        assert balance["vacation_leave"] == 15
    
    def test_validate_valid_request(self, leave_manager):
        """Test valid leave request passes validation."""
        is_valid, msg = leave_manager.validate_leave_request("EMP001", "sick", 2)
        assert is_valid is True
    
    def test_validate_insufficient_balance(self, leave_manager):
        """Test insufficient balance is rejected."""
        is_valid, msg = leave_manager.validate_leave_request("EMP003", "sick", 1)
        assert is_valid is False
        assert "0" in msg  # Should show 0 remaining
    
    def test_validate_exceeds_max_consecutive(self, leave_manager):
        """Test exceeding max consecutive days is rejected."""
        is_valid, msg = leave_manager.validate_leave_request("EMP001", "sick", 5)
        assert is_valid is False
        assert "3" in msg  # max is 3 days
    
    def test_validate_invalid_leave_type(self, leave_manager):
        """Test invalid leave type is rejected."""
        is_valid, msg = leave_manager.validate_leave_request("EMP001", "invalid", 1)
        assert is_valid is False
    
    def test_approve_leave_success(self, leave_manager):
        """Test successful leave approval."""
        success, msg, remaining = leave_manager.approve_leave("EMP001", "sick", 2)
        assert success is True
        assert remaining == 8  # 10 - 2
        
        # Verify balance updated
        balance = leave_manager.get_balance("EMP001")
        assert balance["sick_leave"] == 8
    
    def test_approve_leave_insufficient(self, leave_manager):
        """Test approval fails with insufficient balance."""
        success, msg, remaining = leave_manager.approve_leave("EMP003", "vacation", 5)
        assert success is False


# -------------------------------------------------------------------
# LeaveConversationHandler Tests
# -------------------------------------------------------------------
class TestLeaveConversationHandler:
    
    def test_is_leave_request(self, leave_handler):
        """Test leave request detection."""
        assert leave_handler.is_leave_request("I want to request leave") is True
        assert leave_handler.is_leave_request("apply for leave") is True
        assert leave_handler.is_leave_request("what is the weather?") is False
    
    def test_is_balance_inquiry(self, leave_handler):
        """Test balance inquiry detection."""
        assert leave_handler.is_balance_inquiry("what is my leave balance") is True
        assert leave_handler.is_balance_inquiry("how many leaves left") is True
        assert leave_handler.is_balance_inquiry("hello") is False
    
    def test_fsm_idle_to_awaiting_id(self, leave_handler):
        """Test FSM transitions from IDLE to AWAITING_EMPLOYEE_ID."""
        ctx = LeaveContext()
        response, ctx, is_complete = leave_handler.process_input(
            "I want to request leave", ctx
        )
        assert ctx.state == LeaveState.AWAITING_EMPLOYEE_ID
        assert is_complete is False
    
    def test_fsm_employee_id_valid(self, leave_handler):
        """Test FSM accepts valid employee ID."""
        ctx = LeaveContext()
        ctx.state = LeaveState.AWAITING_EMPLOYEE_ID
        
        response, ctx, is_complete = leave_handler.process_input("EMP001", ctx)
        assert ctx.state == LeaveState.AWAITING_LEAVE_DETAILS
        assert ctx.employee_id == "EMP001"
        assert is_complete is False
    
    def test_fsm_employee_id_invalid(self, leave_handler):
        """Test FSM rejects invalid employee ID."""
        ctx = LeaveContext()
        ctx.state = LeaveState.AWAITING_EMPLOYEE_ID
        
        response, ctx, is_complete = leave_handler.process_input("EMP999", ctx)
        assert ctx.state == LeaveState.AWAITING_EMPLOYEE_ID  # Stay in same state
        assert "not found" in response.lower()
    
    def test_fsm_leave_details_parsed(self, leave_handler):
        """Test FSM parses leave details."""
        ctx = LeaveContext()
        ctx.state = LeaveState.AWAITING_LEAVE_DETAILS
        ctx.employee_id = "EMP001"
        ctx.employee_name = "Test User"
        
        response, ctx, is_complete = leave_handler.process_input(
            "sick leave for 2 days", ctx
        )
        assert ctx.state == LeaveState.CONFIRMING
        assert ctx.leave_type == "sick"
        assert ctx.days == 2
    
    def test_fsm_confirm_yes(self, leave_handler):
        """Test FSM processes confirmation."""
        ctx = LeaveContext()
        ctx.state = LeaveState.CONFIRMING
        ctx.employee_id = "EMP001"
        ctx.employee_name = "Test User"
        ctx.leave_type = "sick"
        ctx.days = 2
        
        response, ctx, is_complete = leave_handler.process_input("yes", ctx)
        assert is_complete is True
        assert "approved" in response.lower() or "8" in response  # 10-2=8
    
    def test_fsm_cancel_any_state(self, leave_handler):
        """Test FSM can cancel from any state."""
        ctx = LeaveContext()
        ctx.state = LeaveState.AWAITING_LEAVE_DETAILS
        ctx.employee_id = "EMP001"
        
        response, ctx, is_complete = leave_handler.process_input("cancel", ctx)
        assert ctx.state == LeaveState.IDLE
        assert is_complete is True
    
    def test_full_flow(self, leave_handler):
        """Test complete leave request flow."""
        ctx = LeaveContext()
        
        # Step 1: Start request
        response, ctx, _ = leave_handler.process_input("I want to request leave", ctx)
        assert ctx.state == LeaveState.AWAITING_EMPLOYEE_ID
        
        # Step 2: Provide ID
        response, ctx, _ = leave_handler.process_input("EMP001", ctx)
        assert ctx.state == LeaveState.AWAITING_LEAVE_DETAILS
        
        # Step 3: Provide details
        response, ctx, _ = leave_handler.process_input("casual leave 1 day", ctx)
        assert ctx.state == LeaveState.CONFIRMING
        
        # Step 4: Confirm
        response, ctx, is_complete = leave_handler.process_input("yes", ctx)
        assert is_complete is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
