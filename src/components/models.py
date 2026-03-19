# components/models.py
"""
Three Specialist Models for SLM-Triage

Administrator (TinyBERT): NLU tasks - classification, extraction, parsing
Communicator (TinyLlama + LoRA): Creative generation - emails, announcements
Analyst (Phi-3 + RAG): Reasoning - policy interpretation, compliance
"""

import os
import re
import logging
import torch
from typing import Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification
from peft import PeftModel

from components.retriever import PolicyRetriever


# ==================================================
# Base Model Interface
# ==================================================
class BaseModel:
    """Base interface for all specialist models."""
    
    def generate(self, prompt: str, context: Dict[str, Any]) -> str:
        raise NotImplementedError


# ==================================================
# Administrator (TinyBERT NLU)
# ==================================================
class Administrator(BaseModel):
    """
    TinyBERT-based NLU model for structured tasks.
    
    Capabilities:
    - Ticket classification
    - Slot extraction
    - Action item extraction
    
    Output: Structured response or JSON
    """

    def __init__(self, model_path: str = None, device: str = None):
        self.logger = logging.getLogger(__name__)
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        if model_path is None:
            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            model_path = os.path.join(project_root, "models", "TinyBERT_General_4L_312D")
        
        self.tokenizer = None
        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load TinyBERT for NLU tasks."""
        if not os.path.exists(model_path):
            self.logger.warning(f"Administrator model not found at {model_path}. Using fallback.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path, local_files_only=True
            ).to(self.device)
            self.model.eval()
            self.logger.info("Administrator (TinyBERT) loaded.")
        except Exception as e:
            self.logger.error(f"Failed to load Administrator: {e}")

    def generate(self, prompt: str, context: Dict[str, Any]) -> str:
        """
        Process structured NLU tasks.
        
        For leave_request use_case: Returns authorization signal.
        The actual conversation is handled by LeaveConversationHandler (Python FSM).
        Administrator does NOT converse - only authorizes workflow.
        """
        use_case = context.get("use_case")
        
        # Leave workflow authorization
        # Returns signal for workflow layer to invoke LeaveConversationHandler
        if use_case == "leave_request":
            return "__LEAVE_WORKFLOW_AUTHORIZED__"
        
        # Balance Inquiry Strategy (Stateless)
        if use_case == "balance_inquiry":
            # Deterministic Regex Extraction
            match = re.search(r"(EMP\d{3})", prompt, re.IGNORECASE)
            if match:
                return f'{{"action": "CHECK_BALANCE", "employee_id": "{match.group(1).upper()}"}}'
            else:
                return '{"action": "ASK_ID"}'
        
        # Ticket Routing Strategy
        if use_case == "ticket_routing":
            reason = context.get("decision_reason", "")
            department = "operations" # Default
            if "ticket_detected:" in reason:
                department = reason.split("ticket_detected:")[1]
            
            # Return deterministic action to start interactive flow
            return f'{{"action": "START_TICKET_FLOW", "department": "{department.upper()}"}}'
            
        # Email Sending Strategy (Authorized)
        if use_case == "email_sending":
            # Context should contain department
            dept = context.get("target_dept", "HR")
            return f'{{"action": "SEND_EMAIL", "department": "{dept.upper()}"}}'
        
        prompt_lower = prompt.lower()
        
        # Detect request type and provide appropriate response
        if any(kw in prompt_lower for kw in ["update", "change", "modify"]):
            return (
                "To update your information, please use the HR self-service portal. "
                "Navigate to 'My Profile' and select the information you wish to modify."
            )
        
        if any(kw in prompt_lower for kw in ["password", "access", "login"]):
            return (
                "For password resets or access issues, please contact IT Helpdesk. "
                "You can also use the 'Forgot Password' link on the login page."
            )
        
        if any(kw in prompt_lower for kw in ["payroll", "salary", "payslip"]):
            return (
                "Payroll information is available in the HR portal under 'My Pay'. "
                "For discrepancies, please raise a ticket with the Payroll team."
            )

        # Default administrative response
        return (
            "This request requires administrative action. "
            "Please use the HR self-service portal or contact HR support directly."
        )


# ==================================================
# Communicator (TinyLlama + LoRA)
# ==================================================
class Communicator(BaseModel):
    """
    TinyLlama with HR LoRA adapter for creative generation.
    
    Modes:
    - email: Slot-based email drafting
    - qa: Constrained HR guidance
    
    Hard Constraints (enforced in code):
    - No approvals
    - No system access claims
    - Max 2-3 sentences
    - Guidance-only tone
    """

    FORBIDDEN_PATTERNS = [
        "please provide",
        "could you provide",
        "i need your",
        "employee id",
        "upload",
        "i have access",
        "i can approve",
        "i can grant",
        "i will process",
        "i can access",
    ]

    def __init__(self, model_path: str, lora_path: str = None, device: str = "cuda"):
        self.logger = logging.getLogger(__name__)
        self.device = device if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        self.model = None
        self._load_model(model_path, lora_path)

    def _load_model(self, model_path: str, lora_path: str = None):
        """Load TinyLlama with optional LoRA adapter."""
        if not os.path.exists(model_path):
            self.logger.warning(f"Communicator base model not found at {model_path}.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            base_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                local_files_only=True
            )

            # Apply LoRA if available
            if lora_path and os.path.exists(lora_path):
                self.logger.info(f"Attaching LoRA adapter from {lora_path}")
                self.model = PeftModel.from_pretrained(base_model, lora_path).to(self.device)
            else:
                self.model = base_model.to(self.device)

            self.model.eval()
            self.logger.info("Communicator (TinyLlama) loaded.")
        except Exception as e:
            self.logger.error(f"Failed to load Communicator: {e}")

    def generate(self, prompt: str, context: Dict[str, Any]) -> str:
        """Generate HR communication."""
        use_case = context.get("use_case", "qa")

        if use_case == "email_draft":
            return self._generate_email_draft(prompt)
        if use_case == "email": # Legacy/Fallback
            return self._generate_email_draft(prompt)
        return self._generate_qa(prompt)

    def _generate_email_draft(self, prompt: str) -> str:
        """Generate generic email draft."""
        # Simple heuristic to extract subject/topic
        # Input: "Send email to HR about leave policy"
        
        # Determine Department (Basic heuristic)
        dept = "HR" # Default
        for d in ["engineering", "finance", "marketing", "sales", "operations"]:
            if d in prompt.lower():
                dept = d.title()
                break
                
        # Determine Subject/Topic
        topic = prompt
        if "about" in prompt.lower():
            topic = prompt.lower().split("about", 1)[1].strip()
        elif "subject" in prompt.lower():
             topic = prompt.lower().split("subject", 1)[1].strip()
             
        # Generate Draft
        # Ideally this would use self.model.generate(), but for stability/speed in this demo 
        # we will use a template if model inference is risky/slow, OR usage of the model if safe.
        # User requirement: "Communicator -> drafts email text only".
        
        subject = f"{topic.title()}"
        body = (
            f"Dear {dept} Team,\n\n"
            f"I am writing regarding: {topic}.\n\n"
            f"Please let me know the next steps.\n\n"
            f"Best regards,\n[Your Name]"
        )
        
        return f"Subject: {subject}\n\n{body}"

    def _generate_email_legacy_unused(self, prompt: str) -> str:
        """Deprecated legacy slot filling"""
        slots = self._extract_email_slots(prompt)

        if slots["leave_type"] is None:
            return "Please specify the type of leave (e.g., sick leave, casual leave)."

        subject = f"{slots['leave_type'].title()} Leave Request"
        body = (
            f"Dear Manager,\n\n"
            f"I would like to request {slots['leave_type']} leave {slots['duration']}.\n\n"
            f"Thank you for your understanding.\n\n"
            f"Kind regards,\n[Your Name]"
        )

        return f"Subject: {subject}\n\n{body}"

    def _generate_qa(self, prompt: str) -> str:
        """Generate constrained HR guidance."""
        # Handle greetings and simple inputs directly (no model call)
        prompt_lower = prompt.lower().strip()
        
        # Greeting patterns
        if prompt_lower in ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]:
            return "Hello! I'm your HR assistant. How can I help you with HR-related questions today?"
        
        # Identity questions - prevent hallucinated names
        if any(phrase in prompt_lower for phrase in ["who are you", "what are you", "your name"]):
            return "I'm an HR assistant chatbot. I can help guide you through HR processes, answer policy questions, and assist with common HR inquiries."
        
        if any(phrase in prompt_lower for phrase in ["who am i", "what's my name", "my name"]):
            return "I don't have access to your personal information. For identity-related questions, please check your HR profile or contact HR support."
        
        # Thank you / goodbye
        if any(phrase in prompt_lower for phrase in ["thank you", "thanks", "bye", "goodbye"]):
            return "You're welcome! If you have any other HR questions, feel free to ask."

        if not self.model or not self.tokenizer:
            return "I can help guide you through HR processes. Please contact HR support for specific actions."

        system_prompt = (
            "You are an HR assistant chatbot. "
            "You do NOT have a personal name or identity. "
            "You do NOT have access to internal systems or employee data. "
            "Give a direct, helpful answer in 1-3 sentences. "
            "Do NOT ask follow-up questions. "
            "Do NOT claim to be a specific person. "
            "If you cannot help directly, say to contact HR support."
        )

        full_prompt = f"{system_prompt}\nQuestion: {prompt}\nAnswer:"

        try:
            inputs = self.tokenizer(
                full_prompt, return_tensors="pt", truncation=True, max_length=512
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=80,
                    do_sample=False,
                    repetition_penalty=1.2,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Extract answer
            if "Answer:" in decoded:
                decoded = decoded.split("Answer:", 1)[1]

            # Apply guardrails
            decoded = self._apply_guardrails(decoded)
            return decoded.strip()

        except Exception as e:
            self.logger.error(f"Communicator generation failed: {e}")
            return "I can guide you on HR processes. Please contact HR support for assistance."

    def _apply_guardrails(self, text: str) -> str:
        """Enforce hard policy constraints."""
        lower = text.lower()

        # Block forbidden patterns
        if any(p in lower for p in self.FORBIDDEN_PATTERNS):
            return (
                "I can guide you on the process, but I don't have access to internal systems. "
                "Please follow the standard HR procedure or contact HR support."
            )

        # Remove hallucinated names (e.g., "My name is Sarah Johnson")
        text = re.sub(r"[Mm]y name is \w+(\s+\w+)?\.?\s*", "", text)
        text = re.sub(r"I am \w+(\s+\w+)?\.?\s*", "I am an HR assistant. ", text)
        
        # Remove email address mentions that look hallucinated
        text = re.sub(r"[Tt]he employee'?s? email\.?.*", "", text)
        
        # Block responses that look confused
        if "who am i" in lower or "what is the issue" in lower:
            return "I can help with HR-related questions. Please describe your HR query."

        # Block questions
        if text.strip().endswith("?"):
            return (
                "I can explain the process, but I'm unable to collect details. "
                "Please use the HR self-service portal or contact HR support."
            )

        # Limit to 2 sentences
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        return ". ".join(sentences[:2]).strip() + ("." if sentences else "")

    def _extract_email_slots(self, text: str) -> Dict[str, Any]:
        """Extract slots for email generation."""
        text = text.lower()

        leave_type = None
        for lt in ["sick", "casual", "vacation", "annual", "maternity", "paternity"]:
            if lt in text:
                leave_type = lt
                break

        duration = "for a few days"
        match = re.search(r"(\d+)\s*day", text)
        if match:
            duration = f"for {match.group(1)} days"

        return {"leave_type": leave_type, "duration": duration}


# ==================================================
# Analyst (Phi-3 + RAG)
# ==================================================
class Analyst(BaseModel):
    """
    Phi-3 Mini with FAISS RAG for policy reasoning.
    
    Responsibilities:
    - Policy interpretation
    - Compliance Q&A
    - Complex reasoning
    
    Hard Limits:
    - Refuses if no evidence
    - Cannot act or route
    - No follow-up questions
    """

    REFUSAL = "The provided policy documents do not contain this information."

    def __init__(
        self,
        phi3_model_path: str,
        embedding_model_name: str,
        vectorstore_dir: str,
        device: str = "cuda",
        top_k: int = 5,
    ):
        self.logger = logging.getLogger(__name__)
        self.device = device if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        self.model = None
        self.retriever = None

        self._load_model(phi3_model_path)
        self._load_retriever(embedding_model_name, vectorstore_dir, top_k)

    def _load_model(self, model_path: str):
        """Load Phi-3 model."""
        if not os.path.exists(model_path):
            self.logger.warning(f"Analyst model not found at {model_path}.")
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                local_files_only=True
            ).to(self.device)
            self.model.eval()
            self.logger.info("Analyst (Phi-3) loaded.")
        except Exception as e:
            self.logger.error(f"Failed to load Analyst: {e}")

    def _load_retriever(self, embedding_model_name: str, vectorstore_dir: str, top_k: int):
        """Load FAISS retriever."""
        try:
            self.retriever = PolicyRetriever(
                vectorstore_dir=vectorstore_dir,
                embedding_model_name=embedding_model_name,
                top_k=top_k
            )
        except Exception as e:
            self.logger.warning(f"Retriever not loaded: {e}")

    def generate(self, prompt: str, context: Dict[str, Any]) -> str:
        """Generate policy-grounded response."""
        # Retrieve relevant documents
        retrieved = []
        if self.retriever:
            try:
                retrieved = self.retriever.retrieve(prompt)
            except Exception as e:
                self.logger.warning(f"Retrieval failed: {e}")

        if not retrieved:
            return self.REFUSAL

        # Calculate confidence
        scores = [c.get("score", 0.0) for c in retrieved]
        confidence = round(sum(scores) / len(scores), 2) if scores else 0.0

        # Build RAG prompt
        rag_prompt = self._build_prompt(prompt, retrieved)

        if not self.model or not self.tokenizer:
            return self.REFUSAL

        try:
            inputs = self.tokenizer(
                rag_prompt, return_tensors="pt", truncation=True, max_length=2048
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = self._extract_answer(decoded)

            if not answer or len(answer.split()) < 8:
                return self.REFUSAL

            return answer

        except Exception as e:
            self.logger.error(f"Analyst generation failed: {e}")
            return self.REFUSAL

    def _build_prompt(self, question: str, retrieved_chunks: list) -> str:
        """Build RAG prompt."""
        policy_text = "\n\n".join(f"- {c.get('text', '')[:600]}" for c in retrieved_chunks)

        return f"""You are an HR Policy Analyst.
Answer the question using ONLY the policy excerpts below.
Do NOT invent information.

Policy Excerpts:
{policy_text}

Question: {question}

Answer:"""

    def _extract_answer(self, decoded: str) -> str:
        """Extract clean answer from model output."""
        # Get content after first "Answer:"
        if "Answer:" in decoded:
            decoded = decoded.split("Answer:", 1)[1]

        # Remove subsequent "Answer:" prefixes (from RAG Q&A pairs)
        import re
        decoded = re.sub(r'\bAnswer:\s*', ' ', decoded)
        decoded = re.sub(r'\bQuestion:?\s*$', '', decoded)  # Remove trailing "Question"
        decoded = re.sub(r'\bQ:\s*', ' ', decoded)
        decoded = re.sub(r'\bA:\s*', ' ', decoded)
        
        # Remove prompt leakage
        bad_patterns = ["you are", "policy excerpts", "question:", "do not", "using only"]
        lines = []
        for line in decoded.splitlines():
            line = line.strip()
            if not line:
                continue
            if any(bad in line.lower() for bad in bad_patterns):
                continue
            lines.append(line)

        text = " ".join(lines).strip()
        
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Limit to first 3 sentences for conciseness
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        if len(sentences) > 3:
            text = '. '.join(sentences[:3]) + '.'
        
        return text