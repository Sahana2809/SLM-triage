"""
Build Policy Vectorstore for RAG

Ingests:
1. PolicyQA dataset (privacy policies with Q&A)
2. Syncora (HR Policies QA)

Creates FAISS index for Analyst retrieval.
"""

import os
import json
import logging
import numpy as np
from typing import List, Dict, Any

try:
    import faiss
except ImportError:
    raise ImportError("Please install faiss-cpu: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise ImportError("Please install sentence-transformers: pip install sentence-transformers")

# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
PROJECT_ROOT = "/home/drive1/SLM-triage"
POLICYQA_DIR = os.path.join(PROJECT_ROOT, "datasets/policyqa")
SYNCORA_PATH = os.path.join(PROJECT_ROOT, "datasets/hr-policies-qa/dataset.jsonl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models/vectorstore")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 512  # Characters per chunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
def load_policyqa(data_dir: str) -> List[Dict[str, str]]:
    """
    Load PolicyQA dataset contexts.
    PolicyQA uses SQuAD-style format: {version, data: [{title, paragraphs: [{context, qas}]}]}
    """
    chunks = []
    
    for split in ["train.json", "dev.json", "test.json"]:
        filepath = os.path.join(data_dir, split)
        if not os.path.exists(filepath):
            logger.warning(f"PolicyQA file not found: {filepath}")
            continue
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Handle SQuAD-style format: {version, data: [...]}
            if isinstance(data, dict) and "data" in data:
                items = data["data"]
                for item in items:
                    # Each item has title and paragraphs
                    paragraphs = item.get("paragraphs", [])
                    title = item.get("title", "unknown")
                    
                    for para in paragraphs:
                        context = para.get("context", "")
                        if not context:
                            continue
                        
                        # Chunk long contexts
                        for i in range(0, len(context), CHUNK_SIZE):
                            chunk = context[i:i+CHUNK_SIZE].strip()
                            if len(chunk) > 50:  # Skip very short chunks
                                chunks.append({
                                    "text": chunk,
                                    "source": "policyqa",
                                    "title": title,
                                    "split": split
                                })
            
            # Handle simple list format (fallback)
            elif isinstance(data, list):
                for item in data:
                    if "context" in item:
                        context = item["context"]
                        for i in range(0, len(context), CHUNK_SIZE):
                            chunk = context[i:i+CHUNK_SIZE].strip()
                            if len(chunk) > 50:
                                chunks.append({
                                    "text": chunk,
                                    "source": "policyqa",
                                    "split": split
                                })
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
    
    logger.info(f"Loaded {len(chunks)} chunks from PolicyQA")
    return chunks


def load_syncora(filepath: str) -> List[Dict[str, str]]:
    """
    Load Syncora HR Policies QA.
    Extract assistant responses as policy knowledge.
    """
    chunks = []
    
    if not os.path.exists(filepath):
        logger.warning(f"Syncora file not found: {filepath}")
        return chunks
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    messages = data.get("messages", [])
                    
                    # Combine Q&A pairs as chunks
                    qa_text = ""
                    for msg in messages:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        if role == "user":
                            qa_text += f"Q: {content}\n"
                        elif role == "assistant":
                            qa_text += f"A: {content}\n"
                    
                    if qa_text.strip():
                        chunks.append({
                            "text": qa_text.strip(),
                            "source": "syncora"
                        })
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        logger.error(f"Error loading Syncora: {e}")
    
    logger.info(f"Loaded {len(chunks)} chunks from Syncora")
    return chunks


def load_hr_multiwoz(filepath: str) -> List[Dict[str, str]]:
    """
    Load HR MultiWOZ dataset and extract leave/policy conversations.
    Creates policy-like chunks from HR assistant knowledge.
    """
    import ast
    import pandas as pd
    
    chunks = []
    
    if not os.path.exists(filepath):
        logger.warning(f"HR MultiWOZ file not found: {filepath}")
        return chunks
    
    try:
        df = pd.read_csv(filepath)
        
        # Extract policy-relevant conversations
        leave_intents = ['time_off_report', 'leave_management']
        
        for _, row in df.iterrows():
            try:
                services = ast.literal_eval(row["service"])
                utterances = ast.literal_eval(row["utterance"])
                
                intent = services[0] if services else None
                
                # Focus on leave-related conversations
                if intent in leave_intents:
                    # Combine full conversation as policy context
                    conv_text = " ".join(utterances)
                    
                    # Create policy-style chunk
                    policy_chunk = f"HR Leave Policy Information: {conv_text}"
                    
                    chunks.append({
                        "text": policy_chunk[:800],  # Limit length
                        "source": "hr_multiwoz",
                        "intent": intent
                    })
            except:
                continue
        
        # Add synthetic leave policy summary
        leave_policy = """
        Leave Policy Summary:
        - Vacation/Annual Leave: Employees may request vacation leave for planned holidays.
        - Sick Leave: Available for medical reasons with appropriate documentation.
        - Time Off Types: Vacation, sick leave, personal days, and compensatory off.
        - Request Process: Submit requests through the HR leave management system.
        - Approval: All leave requires manager approval and should not impact project deliverables.
        - Duration: Leave duration and start/end dates must be specified.
        - Coverage: Employees should arrange work handover before taking leave.
        - Emergency Contact: Provide an emergency contact email for urgent matters.
        """
        chunks.append({
            "text": leave_policy.strip(),
            "source": "hr_policy_summary"
        })
                
    except Exception as e:
        logger.error(f"Error loading HR MultiWOZ: {e}")
    
    logger.info(f"Loaded {len(chunks)} chunks from HR MultiWOZ")
    return chunks


# -------------------------------------------------------------------
# VECTORSTORE BUILDING
# -------------------------------------------------------------------
def build_vectorstore(chunks: List[Dict[str, str]], output_dir: str):
    """Build FAISS index from chunks."""
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    encoder = SentenceTransformer(EMBEDDING_MODEL)
    
    # Extract texts
    texts = [c["text"] for c in chunks]
    
    logger.info(f"Encoding {len(texts)} chunks...")
    embeddings = encoder.encode(texts, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings).astype(np.float32)
    
    # Build FAISS index
    dimension = embeddings.shape[1]
    logger.info(f"Building FAISS index (dimension={dimension})...")
    
    index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim for normalized)
    
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    # Save index
    index_path = os.path.join(output_dir, "index.faiss")
    faiss.write_index(index, index_path)
    logger.info(f"Saved FAISS index to {index_path}")
    
    # Save chunks
    chunks_path = os.path.join(output_dir, "chunks.json")
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2)
    logger.info(f"Saved {len(chunks)} chunks to {chunks_path}")
    
    # Save metadata
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "dimension": dimension,
        "num_chunks": len(chunks),
        "sources": list(set(c["source"] for c in chunks))
    }
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved metadata to {metadata_path}")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------
def main():
    print("=" * 60)
    print("Building Policy Vectorstore for RAG")
    print("=" * 60)
    
    # Load all chunks
    all_chunks = []
    
    print("\nLoading PolicyQA dataset...")
    policyqa_chunks = load_policyqa(POLICYQA_DIR)
    all_chunks.extend(policyqa_chunks)
    
    print("\nLoading Syncora (HR Policies QA)...")
    syncora_chunks = load_syncora(SYNCORA_PATH)
    all_chunks.extend(syncora_chunks)
    
    print("\nLoading HR MultiWOZ (Leave Policies)...")
    hr_multiwoz_path = os.path.join(PROJECT_ROOT, "datasets/hr-multiwoz/hr_multiwoz_ultimate.csv")
    hr_multiwoz_chunks = load_hr_multiwoz(hr_multiwoz_path)
    all_chunks.extend(hr_multiwoz_chunks)
    
    print(f"\nTotal chunks: {len(all_chunks)}")
    
    if not all_chunks:
        print("Error: No chunks loaded. Check dataset paths.")
        return
    
    # Build vectorstore
    print(f"\nBuilding vectorstore in {OUTPUT_DIR}...")
    build_vectorstore(all_chunks, OUTPUT_DIR)
    
    print("\nVectorstore build complete!")


if __name__ == "__main__":
    main()
