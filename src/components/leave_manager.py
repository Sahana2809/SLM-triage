# components/leave_manager.py
"""
Leave Manager - System Authority Layer

Responsibilities:
- Read employee data from CSV
- Validate leave requests against policy
- Mutate leave balances (ONLY component allowed to update data)
- Return authoritative results

No LLM calls - pure Python business logic.
"""

import os
import json
import logging
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional, Tuple


class LeaveManager:
    """
    System authority layer for leave management.
    
    This is the ONLY component allowed to:
    - Read employee leave data
    - Validate against company policy
    - Update leave balances
    """

    def __init__(
        self,
        csv_path: str = None,
        policy_path: str = None
    ):
        self.logger = logging.getLogger(__name__)
        
        # Default paths
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        
        self.csv_path = csv_path or os.path.join(
            project_root, "datasets", "leave-requests", "employee_leaves.csv"
        )
        self.policy_path = policy_path or os.path.join(
            project_root, "datasets", "leave-requests", "leave_policy.json"
        )
        
        # Load policy
        self.policy = self._load_policy()
        
        self.logger.info("LeaveManager initialized.")

    def _load_policy(self) -> Dict[str, Any]:
        """Load leave policy from JSON."""
        if not os.path.exists(self.policy_path):
            self.logger.warning(f"Policy file not found at {self.policy_path}")
            return {}
        
        with open(self.policy_path, "r") as f:
            return json.load(f)

    def _load_employees(self) -> pd.DataFrame:
        """Load employee data from CSV."""
        if not os.path.exists(self.csv_path):
            self.logger.error(f"Employee CSV not found at {self.csv_path}")
            return pd.DataFrame()
        
        return pd.read_csv(self.csv_path)

    def _save_employees(self, df: pd.DataFrame) -> bool:
        """Save employee data to CSV."""
        try:
            df.to_csv(self.csv_path, index=False)
            return True
        except Exception as e:
            self.logger.error(f"Failed to save employee data: {e}")
            return False

    def get_employee(self, employee_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetch employee record by ID.
        
        Returns:
            Employee dict or None if not found
        """
        df = self._load_employees()
        if df.empty:
            return None
        
        employee_id = employee_id.upper().strip()
        match = df[df["employee_id"] == employee_id]
        
        if match.empty:
            return None
        
        return match.iloc[0].to_dict()

    def get_balance(self, employee_id: str) -> Optional[Dict[str, int]]:
        """
        Get remaining leave balance for an employee.
        
        Returns:
            Dict with leave balances or None if employee not found
        """
        employee = self.get_employee(employee_id)
        if not employee:
            return None
        
        return {
            "sick_leave": int(employee.get("sick_leave", 0)),
            "casual_leave": int(employee.get("casual_leave", 0)),
            "vacation_leave": int(employee.get("vacation_leave", 0)),
            "total_used": int(employee.get("total_used", 0))
        }

    def validate_leave_request(
        self,
        employee_id: str,
        leave_type: str,
        days: int
    ) -> Tuple[bool, str]:
        """
        Validate leave request against policy.
        
        Args:
            employee_id: Employee ID
            leave_type: Type of leave (sick, casual, vacation)
            days: Number of days requested
            
        Returns:
            Tuple of (is_valid, message)
        """
        # Normalize leave type
        leave_type = leave_type.lower().strip()
        
        # Check if leave type is valid
        leave_types = self.policy.get("leave_types", {})
        if leave_type not in leave_types:
            msg = self.policy.get("rejection_reasons", {}).get(
                "invalid_leave_type",
                "Invalid leave type."
            )
            return False, msg
        
        # Get employee
        employee = self.get_employee(employee_id)
        if not employee:
            msg = self.policy.get("rejection_reasons", {}).get(
                "invalid_employee",
                "Employee not found."
            )
            return False, msg
        
        # Get policy rules for this leave type
        leave_config = leave_types[leave_type]
        column = leave_config.get("column", f"{leave_type}_leave")
        max_consecutive = leave_config.get("max_consecutive_days", 10)
        
        # Check balance
        remaining = int(employee.get(column, 0))
        if days > remaining:
            msg = self.policy.get("rejection_reasons", {}).get(
                "insufficient_balance",
                "Insufficient leave balance."
            ).format(
                leave_type=leave_type,
                remaining=remaining
            )
            return False, msg
        
        # Check max consecutive days
        if days > max_consecutive:
            msg = self.policy.get("rejection_reasons", {}).get(
                "exceeds_max_consecutive",
                "Exceeds maximum consecutive days."
            ).format(
                max_days=max_consecutive,
                leave_type=leave_type
            )
            return False, msg
        
        return True, "Validation passed."

    def approve_leave(
        self,
        employee_id: str,
        leave_type: str,
        days: int
    ) -> Tuple[bool, str, int]:
        """
        Approve and process leave request.
        
        Args:
            employee_id: Employee ID
            leave_type: Type of leave
            days: Number of days
            
        Returns:
            Tuple of (success, message, remaining_balance)
        """
        # Validate first
        is_valid, validation_msg = self.validate_leave_request(
            employee_id, leave_type, days
        )
        if not is_valid:
            return False, validation_msg, -1
        
        # Load data
        df = self._load_employees()
        employee_id = employee_id.upper().strip()
        leave_type = leave_type.lower().strip()
        
        # Get column name
        leave_config = self.policy.get("leave_types", {}).get(leave_type, {})
        column = leave_config.get("column", f"{leave_type}_leave")
        
        # Find and update employee
        idx = df[df["employee_id"] == employee_id].index
        if idx.empty:
            return False, "Employee not found.", -1
        
        idx = idx[0]
        current_balance = int(df.at[idx, column])
        new_balance = current_balance - days
        
        # Update balances
        df.at[idx, column] = new_balance
        df.at[idx, "total_used"] = int(df.at[idx, "total_used"]) + days
        df.at[idx, "last_updated"] = datetime.now().strftime("%Y-%m-%d")
        
        # Save
        if not self._save_employees(df):
            return False, "Failed to save leave record.", -1
        
        # Build success message
        msg = self.policy.get("response_templates", {}).get(
            "approval_success",
            "Leave approved."
        ).format(
            leave_type=leave_type,
            days=days,
            remaining=new_balance
        )
        
        self.logger.info(
            f"Leave approved: {employee_id}, {leave_type}, {days} days. "
            f"Remaining: {new_balance}"
        )
        
        return True, msg, new_balance

    def get_response_template(self, template_key: str) -> str:
        """Get a response template from policy."""
        return self.policy.get("response_templates", {}).get(
            template_key,
            ""
        )
