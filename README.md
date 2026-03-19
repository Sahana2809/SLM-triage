# HR SLM-Triage System

A deterministic, secure, and tiered HR automation system using Small Language Models (SLMs).

**Objective**: Handle high-volume HR queries (Leave, Tickets, Emails, Policy) locally without monolithic LLM costs or hallucination risks.

---

## 🚀 Features

### 1. Leave Request Automation (Stateful)
- **Flow**: User Request -> PII Redaction -> Intent (TinyBERT) -> Admin Auth -> FSM (Python) -> LeaveManager.
- **Safety**: LLMs never mutate data. `LeaveManager` is the single authority.
- **State**: Deterministic multi-turn conversation (ID -> Dates -> Confirm).
- **Storage**: `datasets/leave-requests/employee_leaves.csv`

### 2. Balance Inquiry (Stateless)
- **Flow**: "Check balance" -> Regex ID Extraction -> Instant Lookup.
- **Speed**: Single-pass, no FSM, no LLM generation for balance numbers.

### 3. Ticket Routing (CSV Inbox)
- **Flow**: "VPN broken" -> Classifier -> Router -> TicketManager -> `datasets/tickets/{dept}.csv`.
- **Interactive Mode**: If ID missing, system asks via FSM before routing.
- **Departments**: Engineering, HR, Finance, Marketing, Sales, Operations.

### 4. Email Generation & Approval (Human-in-the-Loop)
- **Flow**: "Email HR..." -> Communicator (Draft) -> **User Approval Gate (Yes/No)** -> MailerService.
- **Safety**: No email sent without explicit "Yes".
- **Logs**: `datasets/email_logs/{dept}.csv`

### 5. Policy QA (RAG)
**(Placeholder/Prototype)**
- Routing to `Analyst` (Phi-3) for policy questions.

---

## 🛠️ Architecture

- **Router**: Deterministic code-based routing. Priority Rules (Safety > Email > Ticket > Leave > General).
- **Models**:
    - **Administrator** (TinyBERT): Intent & Authorization.
    - **Communicator** (TinyLlama): Drafting & Chat.
    - **Analyst** (Phi-3): Reasoning/Policy.
- **FSMs**: Python-based state machines for all critical paths.
- **UI**: Streamlit with full audit trace.

## 🏃 Usage

1. **Install Dependencies** (env assumed):
   ```bash
   pip install streamlit torch transformers langgraph pandas
   ```

2. **Run UI**:
   ```bash
   cd /home/drive1/SLM-triage
   streamlit run ui/app.py
   ```

3. **Interact**:
   - *Leave*: "I want to apply for sick leave"
   - *Balance*: "Balance for EMP001"
   - *Ticket*: "My salary is wrong"
   - *Email*: "Draft email to HR about benefits"

## 📂 Structure
```
src/
├── components/     # Models, Router, Logic (Leave/Ticket/Email Managers)
├── workflows/      # LangGraph orchestration
├── training/       # Fine-tuning scripts
ui/                 # Streamlit App
datasets/           # CSV Records (Leaves, Tickets, Logs)
models/             # Local SLM weights
```
