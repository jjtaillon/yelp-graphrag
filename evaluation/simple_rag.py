import os
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

# ==========================================================
# 1. CONFIG
# ==========================================================

load_dotenv()

DATA_FILE = "data\\raw\\final_reviews_with_all_columns.parquet"
TOP_K = 5

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
   raise RuntimeError("Missing GOOGLE_API_KEY in .env")

# Gemini endpoints
EMBED_URL = (
   "https://generativelanguage.googleapis.com/v1beta/models/"
   "embedding-001:embedContent"
)

GEN_MODEL = "gemini-2.5-flash"
GEN_URL = (
   f"https://generativelanguage.googleapis.com/v1beta/models/"
   f"{GEN_MODEL}:generateContent"
)

# ==========================================================
# 2. LOAD DATA & EMBEDDINGS
# ==========================================================

print("Loading reviews + embeddings...")
df = pd.read_parquet(DATA_FILE)

# Ensure embeddings exist
df = df[df["embedding"].notna()].reset_index(drop=True)
print(f"Loaded {len(df):,} valid rows")

# Embedding matrix
emb_matrix = np.vstack(df["embedding"].values).astype(np.float32)
norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
emb_matrix_norm = emb_matrix / (norms + 1e-9)

# ==========================================================
# 3. GEMINI HELPERS
# ==========================================================

def get_question_embedding(text: str) -> np.ndarray:
   payload = {
      "model": "models/embedding-001",
      "content": {"parts": [{"text": text}]}
   }

   resp = requests.post(
      EMBED_URL,
      headers={"Content-Type": "application/json"},
      params={"key": API_KEY},
      json=payload,
      timeout=60
   )

   if resp.status_code != 200:
      raise RuntimeError("Gemini embedding error: " + resp.text)

   values = resp.json()["embedding"]["values"]
   return np.array(values, dtype=np.float32)


def generate_answer_with_gemini(question: str, context_blocks: list) -> str:
   ctx = "\n\n".join(context_blocks)

   # Updated prompt to remove KG references
   prompt = f"""
   Use ONLY the following reviews.
   Do NOT hallucinate details not found in the context.

   Question:
   {question}

   Context:
   {ctx}

   Provide a short, accurate answer.
   """

   payload = {"contents": [{"parts": [{"text": prompt}]}]}

   resp = requests.post(
      GEN_URL,
      headers={"Content-Type": "application/json"},
      params={"key": API_KEY},
      json=payload,
      timeout=120
   )

   if resp.status_code != 200:
      return "[Error] " + resp.text

   return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

# ==========================================================
# 4. SEMANTIC SEARCH
# ==========================================================

def semantic_search(question, k=TOP_K):
   q_emb = get_question_embedding(question)
   q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-9)

   sims = emb_matrix_norm @ q_norm
   top_idx = np.argsort(sims)[-k:][::-1]

   hits = df.iloc[top_idx].copy()
   hits["score"] = sims[top_idx]

   return hits

# ==========================================================
# 5. MAIN QA FUNCTION
# ==========================================================

def answer_question(question: str):
   print("\nSearching...")
   hits = semantic_search(question)

   context_blocks = []

   print("\n========== TOP MATCHES ==========")

   for _, row in hits.iterrows():
      rid = row["review_id"]
      text = row["text"]
      # Snippet for display purposes only
      snippet = text[:250] + "..." if len(text) > 250 else text

      print(f"\nReview ID: {rid} | score={row['score']:.3f}")
      print("Review:", snippet)

      # Build context from review text only
      context_blocks.append(
         f"Review (score={row['score']:.3f}): {text}"
      )

   print("\nGenerating answer...")
   answer = generate_answer_with_gemini(question, context_blocks)

   print("\nFINAL ANSWER:\n")
   print(answer)
   print("\n")

   return answer


# ==========================================================
# 6. LOOP
# ==========================================================

def main():
   print("Simplpe RAG ready.")
   while True:
      q = input("\nAsk a question (or 'exit'): ").strip()
      if q.lower() in {"exit", "quit"}:
         break
      if q:
         answer_question(q)

if __name__ == "__main__":
   main()