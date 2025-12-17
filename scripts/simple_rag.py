"""
SIMPLE RAG PIPELINE (NO NEO4J)
---------------------------------
- Load dataset with embeddings
- Compute semantic similarity
- Retrieve top-k reviews
- Feed them to Gemini for answer generation
"""

import os
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# ====================================================
# 1. CONFIG
# ====================================================

load_dotenv()

DATA_FILE = r"C:\Users\aires\Documents\SEMESTER 3\NATURAL LANGUAGE PROCESSING\Group Project RAG\embeddings_pipeline\embedding building scrips\final_reviews_with_business.parquet"
TOP_K = 5

# GEMINI CONFIG
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError(" Missing GEMINI_API_KEY in .env")

EMBED_URL = (   
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "embedding-001:embedContent"
)

GEN_MODEL = "gemini-2.5-flash"
GEN_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEN_MODEL}:generateContent"


# ====================================================
# 2. LOAD DATASET + EMBEDDINGS
# ====================================================

print(" Loading dataset...")
df = pd.read_parquet(DATA_FILE)

if "embedding" not in df.columns:
    raise RuntimeError(" Dataset does not contain 'embedding' column!")

df = df[df["embedding"].notna()].reset_index(drop=True)
print(f" Loaded {len(df):,} rows with embeddings.")

# Build embedding matrix
emb_matrix = np.vstack(df["embedding"].values).astype(np.float32)

# Normalize rows for cosine similarity
row_norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
emb_norm = emb_matrix / (row_norms + 1e-9)


# ====================================================
# 3. EMBEDDING + GENERATION HELPERS
# ====================================================

def get_text_embedding(text: str) -> np.ndarray:
    payload = {
        "model": "models/embedding-001",
        "content": {"parts": [{"text": text}]},
    }

    resp = requests.post(
        EMBED_URL,
        params={"key": API_KEY},
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=60,
    )

    if resp.status_code != 200:
        raise RuntimeError(" Embedding error: " + resp.text)

    values = resp.json()["embedding"]["values"]
    return np.array(values, dtype=np.float32)


def generate_answer(question: str, context_blocks: list) -> str:
    context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are a helpful assistant using ONLY the provided review data to answer questions.

QUESTION:
{question}

CONTEXT (Top matching reviews):
{context_text}

Provide a concise factual answer using only the context. Do NOT hallucinate.
"""

    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    resp = requests.post(
        GEN_URL,
        params={"key": API_KEY},
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )

    if resp.status_code != 200:
        return "[Generation Error] " + resp.text

    return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


# ====================================================
# 4. SEMANTIC SEARCH
# ====================================================

def semantic_search(query: str, top_k: int = TOP_K):
    q_vec = get_text_embedding(query)
    q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-9)

    scores = emb_norm @ q_norm
    idx = np.argsort(scores)[-top_k:][::-1]

    results = df.iloc[idx].copy()
    results["score"] = scores[idx]
    return results


# ====================================================
# 5. QA LOOP
# ====================================================

def answer_question(question: str):
    print("\n Running semantic search...")
    hits = semantic_search(question)

    context_blocks = []

    print("\n=============== Top Results ===============")
    for _, row in hits.iterrows():
        rid = row["review_id"]
        text = row["text"]
        score = row["score"]

        snippet = text[:280] + "..." if len(text) > 280 else text

        print(f"\n Review {rid} (score={score:.3f})")
        print(snippet)

        context_blocks.append(f"[Review score={score:.3f}]\n{snippet}")

    print("\n Generating answer...")
    answer = generate_answer(question, context_blocks)

    print("\n============================================")
    print(" FINAL ANSWER:\n")
    print(answer)
    print("============================================\n")


def main():
    print("Simple RAG system ready!")
    print("Ask a question (or 'exit'): \n")

    while True:
        q = input(">>> ").strip()
        if q.lower() in ["exit", "quit"]:
            break
        if q:
            answer_question(q)


if __name__ == "__main__":
    main()
