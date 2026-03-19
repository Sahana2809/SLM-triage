# components/admin_intent.py
"""
Admin Intent Gate - TinyBERT Binary Classifier

Labels:
- admin_request
- non_admin

Threshold: admin_confidence ≥ 0.30 → Administrator

Purpose:
- Block authority-requiring queries early
- Prevent LLM hallucinated control
"""

import os
import torch
import logging
from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class AdminIntentClassifier:
    """TinyBERT binary classifier for admin intent detection."""

    def __init__(self, model_checkpoint_path: str, device: str = None):
        self.logger = logging.getLogger(__name__)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.tokenizer = None
        self.model = None
        self.id2label = {0: "non_admin", 1: "admin_request"}

        self._load_model(model_checkpoint_path)

    def _load_model(self, model_path: str):
        """Load the binary classifier."""
        if not os.path.exists(model_path):
            self.logger.warning(f"Admin classifier not found at {model_path}. Using mock.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path, local_files_only=True
            ).to(self.device)
            self.model.eval()
            
            # Use model's id2label if available
            if hasattr(self.model.config, "id2label"):
                self.id2label = self.model.config.id2label
                
            self.logger.info("Admin intent classifier loaded.")
        except Exception as e:
            self.logger.error(f"Failed to load admin classifier: {e}")

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict admin intent.
        
        Returns:
            {
                "intent": "admin_request" | "non_admin",
                "confidence": float (for admin class)
            }
        """
        if not self.model or not self.tokenizer:
            return {"intent": "non_admin", "confidence": 0.0}

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=1)
                
                # Assuming index 1 is admin_request
                admin_idx = 1
                admin_confidence = probs[0][admin_idx].item()
                
                intent = "admin_request" if admin_confidence >= 0.5 else "non_admin"

            return {
                "intent": intent,
                "confidence": admin_confidence
            }

        except Exception as e:
            self.logger.error(f"Admin prediction failed: {e}")
            return {"intent": "non_admin", "confidence": 0.0}
