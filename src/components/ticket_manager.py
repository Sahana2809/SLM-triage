"""
TicketManager: System authority for HR ticket routing.
Responsible for generating ticket IDs and persisting messages to department-specific CSVs.
"""

import os
import csv
import uuid
import logging
from datetime import datetime
from typing import Dict, Any, Optional

class TicketManager:
    """
    Handles read/write operations for department ticket inboxes.
    Strictly append-only for new tickets.
    """
    
    DEPARTMENTS = ["engineering", "hr", "finance", "marketing", "sales", "operations"]
    
    def __init__(self, data_dir: str = None):
        self.logger = logging.getLogger(__name__)
        if data_dir is None:
            self.data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "datasets", "tickets"
            )
        else:
            self.data_dir = data_dir
            
        self._ensure_directories()
        
    def _ensure_directories(self):
        """Ensure ticket directory and CSVs exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        for dept in self.DEPARTMENTS:
            filepath = os.path.join(self.data_dir, f"{dept}.csv")
            if not os.path.exists(filepath):
                with open(filepath, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["ticket_id", "timestamp", "employee_id", "subject", "message", "source", "status"])

    def route_ticket(
        self,
        department: str,
        message: str,
        subject: str = "No Subject",
        employee_id: str = "Unknown",
        source: str = "chat"
    ) -> Dict[str, Any]:
        """
        Route a ticket to the specified department's inbox.
        
        Args:
            department: Target department (case-insensitive)
            message: The ticket body
            subject: Summary/Subject line
            employee_id: ID of the sender (optional)
            source: Source of the ticket (email/chat)
            
        Returns:
            Dict containing ticket_id and status.
        """
        dept_key = department.lower().strip()
        if dept_key not in self.DEPARTMENTS:
            self.logger.error(f"Invalid department routing attempt: {department}")
            return {"error": f"Invalid department: {department}", "success": False}
        
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now().isoformat()
        
        row = [ticket_id, timestamp, employee_id, subject, message, source, "NEW"]
        
        filepath = os.path.join(self.data_dir, f"{dept_key}.csv")
        try:
            with open(filepath, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)
            
            self.logger.info(f"Ticket {ticket_id} routed to {dept_key}")
            return {
                "success": True,
                "ticket_id": ticket_id,
                "department": dept_key,
                "message": f"Ticket {ticket_id} successfully created for {dept_key.title()}."
            }
            
        except Exception as e:
            self.logger.error(f"Failed to write ticket to {filepath}: {e}")
            return {"error": str(e), "success": False}
