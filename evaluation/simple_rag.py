import os
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ==========================================================
# 1. CONFIG
# ==========================================================

load_dotenv()

DATA_FILE = "data\\raw\\final_reviews_with_all_columns.parquet"
TOP_K = 5

API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
   raise RuntimeError("Missing GEMINI_API_KEY in .env")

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

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
if not NEO4J_PASSWORD:
   raise RuntimeError("Missing NEO4J_PASSWORD in .env")

# ==========================================================
# 2. LOAD DATA & EMBEDDINGS
# ==========================================================

print("Loading reviews + embeddings...")
df = pd.read_parquet(DATA_FILE)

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

   prompt = f"""
Use ONLY the following reviews + knowledge graph metadata.
Do NOT hallucinate any restaurant not in the context.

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
# 4. NEO4J HELPERS
# ==========================================================

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def fetch_kg_context(review_ids):
   cypher = """
   MATCH (r:Review)-[:ABOUT]->(b:Business)
   WHERE r.review_id IN $rids
   RETURN
      r.review_id AS review_id,
      b.name AS business_name,
      b.city AS city,
      b.stars AS business_stars,
      b.review_count AS business_num_reviews,
      b.categories AS categories,
      b.good_for_kids AS good_for_kids,
      b.wifi AS wifi,
      b.alcohol AS alcohol
   """

   with driver.session(database="neo4j") as session:
      result = session.run(cypher, rids=review_ids)
      rows = [r.data() for r in result]

   return {row["review_id"]: row for row in rows}

# ==========================================================
# 5. SEMANTIC SEARCH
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
# 6. MAIN QA FUNCTION
# ==========================================================

def answer_question(question: str):
   print("\nSearching...")
   hits = semantic_search(question)

   rids = hits["review_id"].tolist()
   kg_map = fetch_kg_context(rids)

   context_blocks = []

   print("\n========== TOP MATCHES ==========")

   for _, row in hits.iterrows():
      rid = row["review_id"]
      text = row["text"]
      snippet = text[:250] + "..." if len(text) > 250 else text

      k = kg_map.get(rid, None)

      if k:
         name = k.get("business_name", "Unknown")
         city = k.get("city", "Unknown")
         stars = k.get("business_stars", "N/A")
         num_rev = k.get("business_num_reviews", "N/A")
         categories = k.get("categories", "N/A")
         kids = k.get("good_for_kids", "Unknown")
         wifi = k.get("wifi", "Unknown")
         alcohol = k.get("alcohol", "Unknown")

         kg_text = (
               f"{name} in {city} — {stars} ({num_rev} reviews). "
               f"Categories: {categories}. Kids: {kids}. WiFi: {wifi}. Alcohol: {alcohol}."
         )
      else:
         kg_text = "No business metadata available."

      print(f"\nReview ID: {rid} | score={row['score']:.3f}")
      print("Review:", snippet)
      print("KG:", kg_text)

      context_blocks.append(
         f"Review (score={row['score']:.3f}): {snippet}\nBusiness: {kg_text}"
      )

   print("\nGenerating answer...")
   answer = generate_answer_with_gemini(question, context_blocks)

   print("\nFINAL ANSWER:\n")
   print(answer)
   print("\n")


# ==========================================================
# 7. LOOP
# ==========================================================

def main():
   print("RAG + Neo4j Knowledge Graph ready.")
   while True:
      q = input("\nAsk a question (or 'exit'): ").strip()
      if q.lower() in {"exit", "quit"}:
         break
      if q:
         answer_question(q)

if __name__ == "__main__":
   main()
