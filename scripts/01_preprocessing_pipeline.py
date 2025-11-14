# Preprocess yelp data and save to parquet files

from datasets import load_dataset, Dataset
from huggingface_hub import login
import pyarrow.parquet as pq
from pathlib import Path
import pyarrow as pa
import pandas as pd
import ast
import gc
import os

# set up hugging face authentication: export HF_TOKEN="your_token_here"
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise ValueError("HF_TOKEN environment variable not set")

login(token=hf_token)

# destination hugging face repo
repo_name = "NLP-yelp/yelp-processed"

# load dataset
data = {
    "business": "https://huggingface.co/datasets/NLP-yelp/yelp-full/resolve/main/yelp_academic_dataset_business.json",
    "review": "https://huggingface.co/datasets/NLP-yelp/yelp-full/resolve/main/yelp_academic_dataset_review.json",
    "tip": "https://huggingface.co/datasets/NLP-yelp/yelp-full/resolve/main/yelp_academic_dataset_tip.json",
    "user": "https://huggingface.co/datasets/NLP-yelp/yelp-full/resolve/main/yelp_academic_dataset_user.json",
}


def filter_and_save_restaurants(output_dir="data/processed/restaurants.parquet"):
    """
    Filter and save restaurant data from the business dataset.
    Extract restaurant IDs.
    """
    business_df = Dataset["business"]

    restaurant_df = []
    restaurant_ids = set()

    for example in business_df:
        categories = example.get("categories")
        state = example.get("state")

        if not isinstance(categories, str):
            continue

        if "Restaurants" in categories and state == "FL":
            restaurant_df.append(example)
            restaurant_ids.add(example["business_id"])

    print("Filtered restaurants...")

    pd.DataFrame(restaurant_df).to_parquet(output_dir, index=False)
    print(f"Saved restaurants to {output_dir}...")

    del business_df
    del restaurant_df
    del categories
    gc.collect()

    print("Extracted restaurant IDs...")

    return restaurant_ids


def filter_users():
    """
    Filter user data from the user dataset.
    Extract user IDs with at least 10 reviews.
    """
    user_df = Dataset["user"]

    user_ids = set()

    for example in user_df:
        if example["review_count"] >= 10:
            user_ids.add(example["user_id"])

    print("Extracted user IDs...")

    del user_df
    gc.collect()

    return user_ids


def filter_and_save_reviews(restaurant_ids, user_ids):
    """
    Filter and save review data from the review dataset.
    Return filtered reviews.
    """

    # filter reviews
    review_df = Dataset["review"]

    review_filtered_df = []

    review_count = 0
    matched_count = 0

    for review in review_df:
        review_count += 1

        if review["user_id"] in user_ids and review["business_id"] in restaurant_ids:
            review_filtered_df.append(review)
            matched_count += 1

        if review_count % 500000 == 0:
            print(
                f"Processed {review_count:,} reviews, matched {matched_count:,} reviews"
            )

    del review_df
    gc.collect()

    # filter tips
    tip_df = Dataset["tip"]

    filtered_tips = []

    tip_count = 0
    tip_matched_count = 0

    for tip in tip_df:
        tip_count += 1

        if tip["user_id"] in user_ids and tip["business_id"] in restaurant_ids:
            filtered_tips.append(tip)
            tip_matched_count += 1

        if tip_count % 100000 == 0:
            print(f"Processed {tip_count:,} tips, matched {tip_matched_count:,} tips")

    del tip_df
    gc.collect()

    # add tips as metadata
    tip_dict = {}

    for tip in filtered_tips:
        key = (tip["user_id"], tip["business_id"])
        if key not in tip_dict:
            tip_dict[key] = tip["text"]
        else:
            tip_dict[key] = tip_dict[key] + " | " + tip["text"]

    merged_reviews = []
    for review in review_filtered_df:
        review_copy = review.copy()
        key = (review["user_id"], review["business_id"])
        review_copy["text_tip"] = tip_dict.get(key)
        merged_reviews.append(review_copy)

    filtered_reviews = merged_reviews

    del review_filtered_df
    del filtered_tips
    del tip_dict
    del merged_reviews
    gc.collect()

    print("Tips added to reviews as metadata...")
    return filtered_reviews


def save_reviews(
    filtered_reviews, output_path="data/processed/reviews.parquet", chunk_size=100_000
):
    """
    Save filtered reviews to Parquet in chunks to avoid high memory use.
    """
    output_path = Path(output_path)

    writer = None
    total = len(filtered_reviews)
    num_chunks = (total + chunk_size - 1) // chunk_size

    print(f"Saving {total:,} reviews to {output_path} in {num_chunks} chunks...")

    for i in range(0, total, chunk_size):
        chunk = filtered_reviews[i : i + chunk_size]
        df_chunk = pd.DataFrame(chunk)

        table = pa.Table.from_pandas(df_chunk)
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)

        del df_chunk
        del chunk
        gc.collect()

        print(f"Saved chunk {i//chunk_size + 1}/{num_chunks}")

    if writer is not None:
        writer.close()

    print(f"Saved all reviews to {output_path}...")


if __name__ == "__main__":
    restaurant_ids = filter_and_save_restaurants()
    user_ids = filter_users()
    filtered_reviews = filter_and_save_reviews(restaurant_ids, user_ids)
    save_reviews(filtered_reviews)

    print("Preprocessing and upload complete.")
