# components/triage.py
"""
HR Intent Triage Classifier - TinyBERT Multi-class

Outputs:
- intent
- confidence
- complexity (deterministic mapping)
- requires_retrieval

Confidence Gate:
- If confidence < 0.65 → downgrade to general_inquiry

Complexity Mapping:
- High: policy, grievance, harassment, safety
- Medium: benefits enrollment, onboarding
- Low: general HR queries
"""

import os
import torch
import logging
from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class TriageClassifier:
    """TinyBERT multi-class intent classifier with complexity mapping."""

    CONFIDENCE_THRESHOLD = 0.65

    # Complexity mappings (deterministic)
    HIGH_COMPLEXITY = {
        "policy_inquiry",
        "performance_review",
        "grievance_redressal",
        "harassment_report",
        "safety_incident_report",
        "workplace_safety_issue",
    }

    MEDIUM_COMPLEXITY = {
        "benefits_enrollment",
        "benefits_inquiry",
        "onboarding_request",
        "goal_setting",
        "relocation_request",
    }

    def __init__(self, model_path: str = None, device: str = None):
        self.logger = logging.getLogger(__name__)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        if model_path is None:
            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            model_path = os.path.join(project_root, "models", "tinybert_triage")

        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self.id2label = {}

        self._load_model()

    def _load_model(self):
        """Load the multi-class classifier."""
        if not os.path.exists(self.model_path):
            self.logger.warning(f"Triage model not found at {self.model_path}. Using mock.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path, local_files_only=True
            ).to(self.device)
            self.model.eval()
            self.id2label = self.model.config.id2label or {}
            self.logger.info("Triage classifier loaded.")
        except Exception as e:
            self.logger.error(f"Failed to load triage classifier: {e}")

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict intent with complexity mapping.
        
        Returns:
            {
                "intent": str,
                "confidence": float,
                "complexity": "low" | "medium" | "high",
                "requires_retrieval": bool
            }
        """
        if not text or not isinstance(text, str):
            return self._safe_default()

        if not self.model or not self.tokenizer:
            return self._safe_default()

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
                
                best_idx = torch.argmax(probs, dim=1).item()
                confidence = probs[0][best_idx].item()
                intent = self.id2label.get(best_idx, str(best_idx))

        except Exception as e:
            self.logger.error(f"Triage prediction failed: {e}")
            return self._safe_default()

        # Confidence gate
        if confidence < self.CONFIDENCE_THRESHOLD:
            self.logger.info(f"Low confidence ({confidence:.2f}), downgrading to general_inquiry")
            intent = "general_inquiry"

        complexity = self._map_complexity(intent)

        return {
            "intent": intent,
            "confidence": confidence,
            "complexity": complexity,
            "requires_retrieval": complexity == "high",
        }

    def _safe_default(self) -> Dict[str, Any]:
        """Safe fallback when triage fails."""
        return {
            "intent": "general_inquiry",
            "confidence": 0.0,
            "complexity": "low",
            "requires_retrieval": False,
        }

    def _map_complexity(self, intent: str) -> str:
        """Deterministic complexity mapping."""
        if intent in self.HIGH_COMPLEXITY:
            return "high"
        if intent in self.MEDIUM_COMPLEXITY:
            return "medium"
        return "low"
