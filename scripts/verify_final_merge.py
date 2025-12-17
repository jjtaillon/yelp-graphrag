import pandas as pd
import numpy as np

FINAL_FILE = r"..\outputs\final_reviews_with_all_columns.parquet"
ORIGINAL_FILE = "final_reviews_FL.parquet"

print("\n🔍 VERIFYING FINAL MERGED DATASET\n")

# =============================
# 1. Load files
# =============================
print("📁 Loading final merged dataset...")
df_final = pd.read_parquet(FINAL_FILE)

print("📁 Loading original dataset...")
df_original = pd.read_parquet(ORIGINAL_FILE)

print("\n📌 Columns in ORIGINAL dataset:")
print(df_original.columns.tolist())
print("\n👀 First 5 rows of ORIGINAL dataset:")
print(df_original.head(5))

# =============================
# 2. Basic shape checks
# =============================
print("\n🔥 Dataset Shapes")
print(f"Original rows: {len(df_original):,}")
print(f"Final rows:    {len(df_final):,}")

if len(df_original) == len(df_final):
    print("✔ Row count matches original file.")
else:
    print("❌ Row count MISMATCH — check merge logic!")

# =============================
# 3. Show schema + first rows
# =============================
print("\n📌 Columns in final dataset:")
print(df_final.columns.tolist())

print("\n👀 First 5 rows:")
print(df_final.head(5))

# =============================
# 4. Embedding verification
# =============================
print("\n🧠 Verifying embeddings...")

if "embedding" not in df_final.columns:
    print("❌ ERROR: 'embedding' column NOT found in final parquet!")
    exit()

valid_embeddings = df_final["embedding"].dropna()
missing_embeddings = len(df_final) - len(valid_embeddings)

print(f"Total embeddings stored: {len(valid_embeddings):,}")
print(f"Missing embeddings:       {missing_embeddings:,}")

if missing_embeddings == 0:
    print("✔ All embeddings are present.")
else:
    print("⚠ WARNING: Some rows are missing embeddings.")

# =============================
# 5. Check embedding dimensions
# =============================
print("\n📐 Checking embedding dimension...")

sample = valid_embeddings.iloc[0]

if isinstance(sample, (list, np.ndarray)):
    dim = len(sample)
    print(f"Embedding dimension detected: {dim}")
    if dim == 768:
        print("✔ Embedding length is correct (768).")
    else:
        print("❌ Incorrect embedding dimension! Expected 768.")
else:
    print("❌ Embedding field is not a list/array — FORMAT ERROR.")

# =============================
# 6. Spot-check embedding alignment
# =============================
print("\n🔎 Spot-checking alignment (row 0):")

print("\nOriginal text:")
print(df_original.loc[0, "text"])

print("\nFinal text:")
print(df_final.loc[0, "text"])

print("\nFirst 10 embedding values:")
print(df_final.loc[0, "embedding"][:10])

print("\n--- DONE ---")
