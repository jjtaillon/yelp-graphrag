import os
import time
import math
import json
import asyncio
import logging
from aiohttp import ClientSession, TCPConnector
import pandas as pd
from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio

# ============================================================
# 1. ENV + LOGGING
# ============================================================

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise RuntimeError(" Missing GEMINI_API_KEY in .env")

logging.basicConfig(
    filename="embedding_async_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

print(" Async Gemini embedding pipeline initialized.")
logging.info("==== ASYNC EMBEDDING JOB STARTED ====")

# ============================================================
# 2. CONFIG
# ============================================================

INPUT_FILE = "final_reviews_FL.parquet"              # original reviews file
CHECKPOINT_DIR = "checkpoints"                       # per-batch outputs
BATCH_SIZE = 10_000                                  # rows per batch
CONCURRENCY = 20                                     # parallel requests
MAX_RETRIES = 8

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Gemini embeddings endpoint (v1beta)
EMBED_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"embedding-001:embedContent?key={API_KEY}"
)

# ============================================================
# 3. ASYNC EMBEDDING CALL  (CORRECT GEMINI SCHEMA)
# ============================================================

async def embed_text(session: ClientSession, text: str, row_id):
    """
    Sends one async embedding request for a single piece of text.
    Uses the SAME JSON schema as your working test_api.py.

    Returns: (row_id, embedding_list_or_None)
    """

    # Skip empty / non-string texts
    if not isinstance(text, str) or text.strip() == "":
        return row_id, None

    # This payload matches your successful test script exactly
    payload = {
        "model": "models/embedding-001",
        "content": {
            "parts": [{"text": text}]
        }
    }

    wait = 1  # exponential backoff (seconds)

    for attempt in range(MAX_RETRIES):
        try:
            async with session.post(EMBED_URL, json=payload, timeout=60) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    # Expect shape: {"embedding": {"values": [...]}}
                    embedding = data.get("embedding", {}).get("values")
                    if embedding is None:
                        logging.error(f"[{row_id}] Missing 'embedding.values' in response: {data}")
                    return row_id, embedding

                elif resp.status in (429, 500, 503):
                    # Rate limit / transient server error -> retry
                    logging.warning(
                        f"[{row_id}] HTTP {resp.status} on attempt {attempt+1}, "
                        f"retrying in {wait}s"
                    )
                    await asyncio.sleep(wait)
                    wait = min(wait * 2, 90)

                else:
                    # Hard error, no retry
                    text_snippet = text[:80].replace("\n", " ")
                    logging.error(
                        f"[{row_id}] Non-retriable HTTP {resp.status}. "
                        f"Snippet: {text_snippet}"
                    )
                    return row_id, None

        except Exception as e:
            logging.warning(
                f"[{row_id}] Exception on attempt {attempt+1}: {e}. "
                f"Retrying in {wait}s"
            )
            await asyncio.sleep(wait)
            wait = min(wait * 2, 90)

    logging.error(f"[{row_id}] FAILED permanently after {MAX_RETRIES} attempts")
    return row_id, None


# ============================================================
# 4. PROCESS ONE BATCH
# ============================================================

async def process_batch(batch: pd.DataFrame, batch_idx: int):
    """
    Process a single batch DataFrame and return a dict: {row_id: embedding}.
    Uses asyncio + limited concurrency for speed.
    """
    connector = TCPConnector(limit=CONCURRENCY)

    async with ClientSession(connector=connector, trust_env=True) as session:
        tasks = [
            embed_text(session, row["text"], row_id)
            for row_id, row in batch.iterrows()
        ]

        # tqdm_asyncio.gather awaits all tasks and shows a progress bar
        results_list = await tqdm_asyncio.gather(
            *tasks,
            total=len(tasks),
            desc=f"Batch {batch_idx}"
        )

    # Convert list of (row_id, embedding) into a dict
    results = {row_id: emb for (row_id, emb) in results_list}
    return results


# ============================================================
# 5. MAIN LOOP
# ============================================================

async def main():
    print(" Loading dataset...")
    df = pd.read_parquet(INPUT_FILE)
    total = len(df)
    print(f"Total rows: {total:,}")

    global_start = time.time()

    # We'll only keep one batch in memory at a time
    num_batches = math.ceil(total / BATCH_SIZE)

    for batch_idx in range(num_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, total)

        print(f"\n⚡ Processing {start:,} → {end:,}  (batch {batch_idx+1}/{num_batches})")
        logging.info(f"Batch {batch_idx+1}/{num_batches}: rows {start} → {end}")

        # Slice a *copy* for this batch so we don't grow memory with embeddings
        batch = df.iloc[start:end].copy()

        # Run async embedding for this batch
        results = await process_batch(batch, batch_idx=batch_idx)

        # Attach embeddings to this batch only
        batch["embedding"] = batch.index.map(results.get)

        # Save checkpoint for this batch
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            f"checkpoint_{start}_{end}.parquet"
        )
        batch.to_parquet(checkpoint_path, index=True)
        logging.info(f"Saved checkpoint: {checkpoint_path}")

        # Progress / ETA
        done = end
        elapsed = time.time() - global_start
        speed = done / elapsed if elapsed > 0 else 0.0
        remaining = total - done
        eta_hours = remaining / speed / 3600 if speed > 0 else float("inf")

        print(f" Batch {batch_idx+1}/{num_batches} done.")
        print(f"   Processed: {done:,}/{total:,} rows")
        print(f"   Throughput: {speed:,.2f} rows/sec")
        print(f"   ETA: {eta_hours:.2f} hours")

    print("\n DONE — all embeddings batches complete.")
    print(" Next: run your merge script (e.g. merge_checkpoints.py) "
          "to combine checkpoints into final_reviews_with_embeddings.parquet.")
    logging.info("==== ASYNC EMBEDDING COMPLETED SUCCESSFULLY ====")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())
