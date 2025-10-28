# Preprocess yelp data and upload to huggingface datasets hub
from datasets import load_dataset, Dataset
from huggingface_hub import login
import os

# set up hugging face authentication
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

dataset = load_dataset("json", data_files=data, streaming=True)


def preprocessing():
    # filter businesses
    business_df = dataset["business"]

    restaurant_df = []

    for example in business_df:
        categories = example.get("categories")
        if not isinstance(example["categories"], str):
            continue
        if "Restaurants" in categories:
            restaurant_df.append(example)

    print(f"Filtered restaurants: {len(restaurant_df)}")

    # filter users
    user_df = dataset["user"]

    user_filtered_df = []

    for example in user_df:
        if example["review_count"] >= 10:
            user_filtered_df.append(example)

    print(f"Filtered users: {len(user_filtered_df)}")

    # filter reviews
    review_df = dataset["review"]

    valid_user_ids = {user["user_id"] for user in user_filtered_df}
    valid_business_ids = {business["business_id"] for business in restaurant_df}

    review_filtered_df = []

    review_count = 0
    matched_count = 0

    for review in review_df:
        review_count += 1

        if (
            review["user_id"] in valid_user_ids
            and review["business_id"] in valid_business_ids
        ):
            review_filtered_df.append(review)
            matched_count += 1

        if review_count % 100000 == 0:
            print(
                f"Processed {review_count:,} reviews, matched {matched_count:,} reviews"
            )

    # filter tips
    tip_df = dataset["tip"]

    filtered_tips = []

    tip_count = 0
    tip_matched_count = 0

    for tip in tip_df:
        tip_count += 1

        if (
            tip["user_id"] in valid_user_ids
            and tip["business_id"] in valid_business_ids
        ):
            filtered_tips.append(tip)
            tip_matched_count += 1

        if tip_count % 100000 == 0:
            print(f"Processed {tip_count:,} tips, matched {tip_matched_count:,} tips")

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

    print(f"\nMerge complete:")
    print(f"Total merged reviews: {len(filtered_reviews):,}")
    print(
        f"Reviews with tips: {sum(1 for r in filtered_reviews if r['text_tip'] is not None):,}"
    )

    # Process and upload businesses first (usually smaller)
    print("\nUploading businesses...")
    business_dataset = Dataset.from_list(restaurant_df)
    business_dataset.push_to_hub(
        repo_name, private=False, token=hf_token, split="restaurants"
    )
    print(f"Uploaded {len(restaurant_df):,} restaurants")

    # Process and upload reviews in batches
    batch_size = 100000  # Adjust this based on your memory constraints
    total_reviews = len(filtered_reviews)

    for i in range(0, total_reviews, batch_size):
        batch = filtered_reviews[i : min(i + batch_size, total_reviews)]
        print(
            f"\nProcessing review batch {i//batch_size + 1}/{(total_reviews + batch_size - 1)//batch_size}"
        )

        # Create dataset from batch
        review_batch_dataset = Dataset.from_list(batch)

        # For first batch, create the dataset; for subsequent batches, append
        if i == 0:
            review_batch_dataset.push_to_hub(
                repo_name, split="reviews", private=False, token=hf_token
            )
        else:
            review_batch_dataset.push_to_hub(
                repo_name,
                private=False,
                token=hf_token,
                split="reviews",
            )

        print(
            f"Uploaded reviews {i:,} to {min(i + batch_size, total_reviews):,} of {total_reviews:,}"
        )


if __name__ == "__main__":
    processed_datasets = preprocessing()
    print("\nPreprocessing and upload complete.")
