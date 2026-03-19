"""
MailerService: System authority for sending emails.
Responsible for logging sent emails to department-specific CSV logs.
"""

import os
import csv
import uuid
import logging
from datetime import datetime
from typing import Dict, Any, Optional

class MailerService:
    """
    Handles logging of 'sent' emails to persistent storage.
    Strictly append-only.
    """
    
    DEPARTMENTS = ["engineering", "hr", "finance", "marketing", "sales", "operations"]
    
    def __init__(self, data_dir: str = None):
        self.logger = logging.getLogger(__name__)
        if data_dir is None:
            self.data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "datasets", "email_logs"
            )
        else:
            self.data_dir = data_dir
            
        self._ensure_directories()
        
    def _ensure_directories(self):
        """Ensure email log directory and CSVs exist."""
        os.makedirs(self.data_dir, exist_ok=True)
        for dept in self.DEPARTMENTS:
            filepath = os.path.join(self.data_dir, f"{dept}.csv")
            if not os.path.exists(filepath):
                with open(filepath, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["email_id", "timestamp", "employee_id", "subject", "body", "status"])

    def send_email(
        self,
        department: str,
        subject: str,
        body: str,
        employee_id: str = "System"
    ) -> Dict[str, Any]:
        """
        'Send' an email by logging it.
        
        Args:
            department: Target department (case-insensitive)
            subject: Email subject
            body: Email body
            employee_id: Sender ID (optional)
            
        Returns:
            Dict containing email_id and status.
        """
        dept_key = department.lower().strip()
        if dept_key not in self.DEPARTMENTS:
            self.logger.error(f"Invalid department email attempt: {department}")
            return {"error": f"Invalid department: {department}", "success": False}
        
        email_id = f"MSG-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now().isoformat()
        
        # Clean text for CSV safety (basic)
        clean_body = body.replace("\n", " \\n ").replace("\r", "")
        
        row = [email_id, timestamp, employee_id, subject, clean_body, "SENT"]
        
        filepath = os.path.join(self.data_dir, f"{dept_key}.csv")
        try:
            with open(filepath, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)
            
            self.logger.info(f"Email {email_id} sent to {dept_key}")
            return {
                "success": True,
                "email_id": email_id,
                "department": dept_key,
                "message": f"Email successfully sent to {dept_key.title()}"
            }
            
        except Exception as e:
            self.logger.error(f"Failed to log email to {filepath}: {e}")
            return {"error": str(e), "success": False}
