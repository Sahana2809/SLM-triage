# components/pii.py
"""
PII Redaction (Regex + NER)

Detects:
- Names (via NER)
- Emails (regex)
- Phone numbers (regex)
- SSN patterns (regex)

Replaces with placeholders.
Stores pii_trace for audit.

ALWAYS RUNS FIRST. Non-negotiable.
"""

import re
import logging
from typing import Dict, Any, List

# Try importing transformers for NER, fallback to regex-only
try:
    from transformers import pipeline
    NER_AVAILABLE = True
except ImportError:
    NER_AVAILABLE = False


class PIIRedactor:
    """PII redaction with regex and NER."""

    # Regex patterns
    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    PHONE_PATTERN = re.compile(r'\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b')
    SSN_PATTERN = re.compile(r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b')
    DATE_PATTERN = re.compile(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b')

    def __init__(self, use_ner: bool = True):
        self.logger = logging.getLogger(__name__)
        self.use_ner = use_ner and NER_AVAILABLE
        self.ner_pipeline = None

        if self.use_ner:
            try:
                # Using DistilBERT for faster PII detection
                self.ner_pipeline = pipeline(
                    "ner",
                    model="elastic/distilbert-base-cased-finetuned-conll03-english",
                    aggregation_strategy="simple"
                )
                self.logger.info("DistilBERT NER pipeline loaded for PII detection.")
            except Exception as e:
                self.logger.warning(f"NER pipeline failed to load: {e}. Using regex only.")
                self.use_ner = False


    def redact(self, text: str) -> Dict[str, Any]:
        """
        Redact PII from text.
        
        Returns:
            {
                "text": redacted_text,
                "pii_trace": {entity_type: [found_values]}
            }
        """
        if not text:
            return {"text": "", "pii_trace": {}}

        pii_trace = {
            "EMAIL": [],
            "PHONE": [],
            "SSN": [],
            "DATE": [],
            "PER": [],  # Names
            "ORG": [],  # Organizations
        }

        redacted = text

        # Regex-based redaction
        for match in self.EMAIL_PATTERN.findall(redacted):
            pii_trace["EMAIL"].append(match)
            redacted = redacted.replace(match, "<EMAIL>")

        for match in self.PHONE_PATTERN.findall(redacted):
            pii_trace["PHONE"].append(match)
            redacted = redacted.replace(match, "<PHONE>")

        for match in self.SSN_PATTERN.findall(redacted):
            pii_trace["SSN"].append(match)
            redacted = redacted.replace(match, "<SSN>")

        for match in self.DATE_PATTERN.findall(redacted):
            pii_trace["DATE"].append(match)
            redacted = redacted.replace(match, "<DATE>")

        # NER-based redaction (names, organizations)
        if self.use_ner and self.ner_pipeline:
            try:
                entities = self.ner_pipeline(redacted)
                # Sort by start position descending to avoid index shift during replacement
                entities = sorted(entities, key=lambda x: x["start"], reverse=True)
                
                for entity in entities:
                    entity_type = entity["entity_group"]
                    word = entity["word"]
                    
                    if entity_type == "PER":
                        pii_trace["PER"].append(word)
                        redacted = redacted[:entity["start"]] + "<NAME>" + redacted[entity["end"]:]
                    elif entity_type == "ORG":
                        pii_trace["ORG"].append(word)
                        redacted = redacted[:entity["start"]] + "<ORG>" + redacted[entity["end"]:]
            except Exception as e:
                self.logger.warning(f"NER redaction failed: {e}")

        # Clean up pii_trace (remove empty lists)
        pii_trace = {k: v for k, v in pii_trace.items() if v}

        return {"text": redacted, "pii_trace": pii_trace}
