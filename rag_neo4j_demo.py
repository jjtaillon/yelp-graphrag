import os
import time
import pandas as pd
import numpy as np
from neo4j import GraphDatabase
from dotenv import load_dotenv
import requests

# ============================================================
# 1. ENV + CONFIG
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

FINAL_FILE = "outputs/final_reviews_with_all_columns.parquet"

# Limit how many reviews to push to Neo4j for this DEMO
MAX_REVIEWS = 10_000   # you can increase later

EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"embedding-001:embedContent?key={GEMINI_API_KEY}"
)

# ============================================================
# 2. GEMINI EMBEDDING FOR QUERIES
# (SAME SCHEMA AS YOUR MAIN PIPELINE)
# ============================================================

def embed_query(text: str):
    """Embed user query using Gemini embedding-001."""
    if not GEMINI_API_KEY:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")

    payload = {
        "model": "models/embedding-001",
        "content": {
            "parts": [{"text": text}]
        }
    }

    resp = requests.post(EMBED_URL, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    emb = data.get("embedding", {}).get("values")
    if emb is None:
        raise RuntimeError(f"Bad embedding response: {data}")
    return emb

# ============================================================
# 3. NEO4J CONNECTION
# ============================================================

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# ============================================================
# 4. BUILD A SMALL KG FROM YOUR FINAL PARQUET
# ============================================================

def build_small_kg():
    """
    Build a small test KG:
      - (:User {user_id})
      - (:Business {business_id})
      - (:Review {review_id, text, stars, embedding})
      - (u)-[:WROTE]->(r)
      - (r)-[:REVIEWS]->(b)
    Uses only first MAX_REVIEWS rows for demo.
    """

    print(" Loading final dataset...")
    df = pd.read_parquet(FINAL_FILE)

    if "embedding" not in df.columns:
        raise RuntimeError("Final file has no 'embedding' column.")

    print(f"Total rows in final dataset: {len(df):,}")
    df = df.head(MAX_REVIEWS).copy()
    print(f"Using first {len(df):,} rows for KG demo.")

    # Basic cleanup: keep only required columns
    needed_cols = ["review_id", "user_id", "business_id", "text", "stars", "embedding"]
    for col in needed_cols:
        if col not in df.columns:
            raise RuntimeError(f"Column missing in final file: {col}")

    df = df[needed_cols]

    with driver.session() as session:
        # Constraints (idempotent)
        print("Creating constraints (if not exist)...")
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE;")
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (b:Business) REQUIRE b.business_id IS UNIQUE;")
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (r:Review) REQUIRE r.review_id IS UNIQUE;")

        # Optionally clear old test data (CAREFUL IN REAL DB)
        print("⚠ Deleting existing :Review/:User/:Business test nodes...")
        session.run("MATCH (r:Review) DETACH DELETE r;")
        session.run("MATCH (u:User) DETACH DELETE u;")
        session.run("MATCH (b:Business) DETACH DELETE b;")

        # Insert in batches
        batch_size = 500
        total = len(df)
        print("🚀 Importing into Neo4j...")
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            chunk = df.iloc[start:end]

            rows = []
            for _, row in chunk.iterrows():
                rows.append({
                    "review_id": row["review_id"],
                    "user_id": row["user_id"],
                    "business_id": row["business_id"],
                    "text": row["text"],
                    "stars": int(row["stars"]) if not pd.isna(row["stars"]) else None,
                    "embedding": row["embedding"],
                })

            session.run(
                """
                UNWIND $rows AS row
                MERGE (u:User {user_id: row.user_id})
                MERGE (b:Business {business_id: row.business_id})
                MERGE (r:Review {review_id: row.review_id})
                  SET r.text = row.text,
                      r.stars = row.stars,
                      r.embedding = row.embedding
                MERGE (u)-[:WROTE]->(r)
                MERGE (r)-[:REVIEWS]->(b)
                """,
                rows=rows
            )

            print(f"  Inserted rows {start}–{end}")

        print("KG import complete.")

        # Create vector index on :Review(embedding)
        print("📌 Creating vector index (if not exists)...")
        session.run("""
        CREATE VECTOR INDEX review_embedding_idx
        IF NOT EXISTS
        FOR (r:Review)
        ON r.embedding
        OPTIONS {
          indexConfig: {
            `vector.dimensions`: 768,
            `vector.similarity_function`: 'cosine'
          }
        };
        """)

        print(" Vector index ready.")

# ============================================================
# 5. RUN A RAG QUERY: USER QUESTION → VECTOR SEARCH
# ============================================================

def answer_question(question: str, top_k: int = 5):
    """
    1. Embed question
    2. Vector search in Neo4j
    3. Return top_k reviews
    """
    print(f"\n❓ User question: {question}\n")

    q_emb = embed_query(question)

    with driver.session() as session:
        # Neo4j vector search
        result = session.run(
            """
            CALL db.index.vector.queryNodes(
              'review_embedding_idx',
              $top_k,
              $embedding
            )
            YIELD node, score
            RETURN node.review_id AS review_id,
                   node.text AS text,
                   node.stars AS stars,
                   score
            ORDER BY score DESC
            """,
            embedding=q_emb,
            top_k=top_k
        )

        hits = list(result)

    if not hits:
        print("⚠ No matches found in Neo4j.")
        return

    print(f"🔎 Top {len(hits)} matching reviews:\n")
    for i, rec in enumerate(hits, start=1):
        print(f"[{i}] score={rec['score']:.4f}  stars={rec['stars']}")
        print(rec["text"][:200].replace("\n", " "), "...\n")

# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":
    # 1) Build a small KG (only once; comment out later if not needed)
    build_small_kg()

    # 2) Simple interactive loop
    while True:
        q = input("\nType a question about the reviews (or 'quit'): ").strip()
        if not q or q.lower() in {"q", "quit", "exit"}:
            break
        answer_question(q, top_k=5)

    driver.close()
    print("\n Done.")
