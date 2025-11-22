from datasets import load_dataset, Dataset
from transformers import pipeline
from huggingface_hub import login
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns
import pandas as pd
import numpy as np
import json
import ast
import re
import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

category_cache = {}
removed_categories, kept_categories = [], []


def preprocess_text_fields(df):
    """
    Perform text normalization and cleaning for all text-based fields
    before semantic classification.
    """
    # --- 1️ - Normalize and strip common text fields ---
    text_fields = ["name", "address", "city", "state", "postal_code"]
    for col in text_fields:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace(r"\s+", " ", regex=True)

    # --- 2️ - Normalize categories (lowercase, strip punctuation) ---
    def normalize_categories(c):
        if isinstance(c, str):
            # remove extra symbols like "&", "/", ".", etc.
            c = re.sub(r"[^\w\s,]", "", c)
            cats = [cat.strip().title() for cat in c.split(",") if cat.strip()]
            return cats
        elif isinstance(c, list):
            return [
                re.sub(r"[^\w\s]", "", cat).strip().title()
                for cat in c
                if isinstance(cat, str)
            ]
        return []

    df["categories"] = df["categories"].apply(normalize_categories)

    # --- 3️ - Ensure numeric fields are clean before semantic filtering ---
    df["stars"] = pd.to_numeric(df["stars"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce")
    df.loc[~df["stars"].between(1, 5), "stars"] = np.nan
    df.loc[df["review_count"] < 0, "review_count"] = np.nan

    # --- 4️ - Text standardization for additional fields ---
    df["is_open"] = df["is_open"].astype(bool)
    df["state"] = df["state"].str.upper()
    df["city"] = df["city"].str.title()
    df["name"] = df["name"].str.title()

    return df


def load_and_clean():
    """
    Load restaurant and review datasets from Hugging Face.
    """

    print("Loading restaurant and review datasets...")
    # load dataset
    restaurants = load_dataset(
        "NLP-yelp/yelp-processed",
        data_files="restaurants_FL.parquet",
        split="train",
        token=True,
    )
    reviews = load_dataset(
        "NLP-yelp/yelp-processed",
        data_files="reviews_FL.parquet",
        split="train",
        token=True,
    )

    restaurant_df = restaurants.to_pandas()
    review_df = reviews.to_pandas()

    print(f"Loaded {len(restaurant_df)} restaurants and {len(review_df)} reviews.")

    restaurant_df = preprocess_text_fields(restaurant_df)

    print("Text cleaning and normalization complete (pre-semantic stage).")

    return restaurant_df, review_df


# Helper function to classify categories
def classify_category(cat, threshold=0.7):
    """Return True if category is food-related and not generic 'Restaurants'."""
    # Exclude trivial or duplicate category names up front
    if cat.lower().strip() in ["restaurant", "restaurants"]:
        removed_categories.append(cat)
        category_cache[cat] = False
        return False

    if cat in category_cache:
        return category_cache[cat]

    # Zero-shot semantic check
    res = zero_shot(
        cat,
        candidate_labels=["Food & Dining", "Not Food"],
        multi_label=False,
    )
    keep = res["labels"][0] == "Food & Dining" and res["scores"][0] >= threshold
    category_cache[cat] = keep

    if keep:
        kept_categories.append(cat)
    else:
        removed_categories.append(cat)

    return keep


# Cleaning and filtering function
def filter_categories(row):
    """Filter non-food categories and remove generic 'Restaurants' entries."""
    cats = []
    if isinstance(row.get("categories"), str):
        cats = [c.strip() for c in row["categories"].split(",") if c.strip()]
    elif isinstance(row.get("categories"), list):
        cats = [
            c.strip() for c in row["categories"] if isinstance(c, str) and c.strip()
        ]

    # Apply semantic filter + explicit "Restaurants" removal
    filtered = [c for c in cats if classify_category(c)]
    row["categories"] = [
        c for c in filtered if c.lower() not in ["restaurants", "restaurant"]
    ]
    return row


def semantic_category_filtering(df):
    tqdm.pandas()
    print("Filtering categories with zero-shot model (excluding 'Restaurants')...")
    df = df.progress_apply(filter_categories, axis=1)
    print("Category filtering complete (generic 'Restaurants' removed).")

    original_counts = df["categories"].apply(lambda x: len(str(x).split(",")))
    cleaned_counts = df["categories"].apply(lambda x: len(x))

    print("\nAverage categories per restaurant:")
    print(f"Before filtering: {original_counts.mean():.2f}")
    print(f"After filtering:  {cleaned_counts.mean():.2f}")

    print("\n Unique categories removed:", len(set(removed_categories)))
    print(" Unique categories kept:", len(set(kept_categories)))
    print("\n Sample removed:", list(set(removed_categories))[:25])
    print("Sample kept:", list(set(kept_categories))[:25])

    df_exploded = df.explode("categories")
    top_cats = df_exploded["categories"].value_counts().head(15)

    if len(top_cats) > 0:
        plt.figure(figsize=(10, 5))
        top_cats.plot(kind="bar", color="orange")
        plt.title("Top 15 Restaurant Categories (After Filtering)")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.savefig("outputs/top_15_restaurant_categories_after_filtering.png")
    else:
        print(" No categories left — consider lowering threshold to 0.65.")

    return df


def normalize_restaurant_data(df):
    """
    Comprehensive normalization of restaurant metadata fields.
    Handles case, spacing, numeric validation, ZIP codes, and outlier detection.
    """
    # --- Text Standardization ---
    df["name"] = df["name"].astype(str).str.strip().str.title().replace({"": None})
    df["city"] = df["city"].astype(str).str.strip().str.title().replace({"": None})
    df["state"] = df["state"].astype(str).str.strip().str.upper().replace({"": None})
    df["address"] = df["address"].astype(str).str.strip().replace({"": None})

    # --- Postal Code Validation (US ZIP) ---
    df["postal_code"] = (
        df["postal_code"]
        .astype(str)
        .str.extract(r"(\d{5})")[0]  # kept only valid 5-digit ZIPs
        .replace({np.nan: None})
    )

    # --- Categories: split comma-separated values ---
    def split_categories(c):
        if isinstance(c, str):
            return [cat.strip() for cat in c.split(",") if cat.strip()]
        elif isinstance(c, list):
            return [cat.strip() for cat in c if isinstance(cat, str) and cat.strip()]
        return []

    df["categories"] = df["categories"].apply(split_categories)

    # --- Boolean Conversion ---
    df["is_open"] = df["is_open"].astype(bool)

    # --- Numeric Validation and Outlier Flagging ---
    df["stars"] = pd.to_numeric(df["stars"], errors="coerce")
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce")

    # Replace invalid star ratings or negative reviews with NaN
    invalid_star_mask = ~df["stars"].between(1, 5)
    invalid_review_mask = df["review_count"] < 0
    df.loc[invalid_star_mask, "stars"] = np.nan
    df.loc[invalid_review_mask, "review_count"] = np.nan

    # print outliers for review
    print(f" Invalid stars fixed: {invalid_star_mask.sum()}")
    print(f" Negative review counts fixed: {invalid_review_mask.sum()}")

    # --- Drop empty essential fields ---
    df = df.dropna(subset=["name", "city", "state"]).reset_index(drop=True)

    print("Metadata normalization complete.")

    plt.figure(figsize=(10, 5))
    df["city"].value_counts().head(20).plot(kind="barh", color="skyblue")
    plt.title("Top 20 Cities by Number of Restaurants")
    plt.xlabel("Count")
    plt.gca().invert_yaxis()
    plt.savefig("outputs/top_20_cities_by_number_of_restaurants.png")

    return df


def clean_reviews(df):
    """
    Clean Yelp-style reviews dataset:
    normalize text, fix types, handle duplicates, and remove invalid entries.
    """

    df = df.copy()

    # --- 1️ Drop duplicates ---
    dup_review = df.duplicated(subset=["review_id"]).sum()
    dup_userbiz = df.duplicated(subset=["user_id", "business_id"]).sum()
    print(
        f" Duplicate review_id: {dup_review} | Duplicate user-business: {dup_userbiz}"
    )

    df = df.drop_duplicates(subset=["review_id"])
    df = df.drop_duplicates(subset=["user_id", "business_id"])

    # --- 2️ Ensure proper data types ---
    df["stars"] = pd.to_numeric(df["stars"], errors="coerce")
    df["useful"] = pd.to_numeric(df["useful"], errors="coerce").fillna(0).astype(int)
    df["funny"] = pd.to_numeric(df["funny"], errors="coerce").fillna(0).astype(int)
    df["cool"] = pd.to_numeric(df["cool"], errors="coerce").fillna(0).astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # --- 3️ Clean text ---
    df["text"] = (
        df["text"]
        .astype(str)
        .str.replace(r"http\S+|www\S+", "", regex=True)  # remove URLs
        .str.replace(r"[^A-Za-z0-9.,!?'\s]", " ", regex=True)  # remove non-text symbols
        .str.replace(r"\s+", " ", regex=True)  # normalize spaces
        .str.strip()
        .str.lower()
    )

    # --- 4️ Drop missing or too-short reviews ---
    df["text_len"] = df["text"].str.len()
    before = len(df)
    df = df[
        df["text_len"] >= 5
    ]  # keep only reviews with at least 20 characters ---> I am not sure if we should really drop short reviews and how short should they be
    after = len(df)
    print(f" Dropped {before - after} short/empty reviews")

    # --- 5️ Keep valid star ratings only ---
    invalid_stars = (~df["stars"].between(1, 5)).sum()
    df.loc[~df["stars"].between(1, 5), "stars"] = np.nan
    print(f" Invalid stars fixed: {invalid_stars}")

    # --- 6️ Final cleanup ---
    df = df.dropna(subset=["text", "stars", "user_id", "business_id"])
    df = df.reset_index(drop=True)

    print(f" Cleaned reviews shape: {df.shape}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(df["text_len"], bins=40, ax=axes[0], color="steelblue")
    axes[0].set_title("Review Text Length Distribution")
    axes[0].set_xlabel("Characters per Review")

    sns.histplot(df["stars"], bins=5, ax=axes[1], color="gold")
    axes[1].set_title("Star Rating Distribution")
    axes[1].set_xlabel("Stars")

    plt.tight_layout()
    plt.savefig("outputs/review_text_length_and_star_distribution.png")

    return df


def parse_attributes(attr_str):
    try:
        return ast.literal_eval(attr_str)
    except Exception:
        return {}


def separate_attribute(df, attribute_key, new_column_name):
    df[new_column_name] = df["attributes"].apply(
        lambda d: d.get(attribute_key) if isinstance(d, dict) else None
    )


def try_eval(x):
    if isinstance(x, str) and x.strip().startswith("{"):
        try:
            return ast.literal_eval(x)
        except:
            return x
    return x


def attributes_metadata(df):
    if type(df.loc[0, "attributes"]) != dict:
        df["parsed_attributes"] = df["attributes"].apply(parse_attributes)

    attributes_to_separate = [
        "Alcohol",
        "BestNights",
        "BusinessAcceptsCreditCards",
        "BusinessParking",
        "DietaryRestrictions",
        "DogsAllowed",
        "DriveThru",
        "GoodForDancing",
        "GoodForKids",
        "HappyHour",
        "OutdoorSeating",
        "RestaurantsReservations",
        "WiFi",
    ]

    attribute_names = [
        "alcohol",
        "best_nights",
        "accepts_credit_cards",
        "business_parking",
        "dietary_restrictions",
        "dogs_allowed",
        "drive_thru",
        "good_for_dancing",
        "good_for_kids",
        "happy_hour",
        "outdoor_seating",
        "restaurants_reservations",
        "wifi",
    ]

    for attributes_to_separate, attribute_name in zip(
        attributes_to_separate, attribute_names
    ):
        separate_attribute(df, attributes_to_separate, attribute_name)

    df = df.applymap(try_eval)

    # Standardize categorical columns

    # 1. alcohol
    df["alcohol"] = (
        df["alcohol"]
        .map(
            {
                "u'none'": "None",
                "'none'": "None",
                "u'full_bar'": "Full Bar",
                "'full_bar'": "Full Bar",
                "u'beer_and_wine'": "Beer and Wine",
                "'beer_and_wine'": "Beer and Wine",
                None: "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 2. best_nights
    def summarize_best_nights(entry):
        if not isinstance(entry, dict):
            return "Unknown"
        nights = [k.capitalize() for k, v in entry.items() if v]
        return ", ".join(nights) if nights else "Unknown"

    df["best_nights"] = df["best_nights"].apply(summarize_best_nights)

    # 3. accepts_credit_cards
    df["accepts_credit_cards"] = (
        df["accepts_credit_cards"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                "None": "Unknown",
                None: "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 4. business_parking
    def summarize_parking(entry):
        if not isinstance(entry, dict):
            return "Unknown"
        options = [k.replace("_", " ").capitalize() for k, v in entry.items() if v]
        return ", ".join(options) if options else "Unknown"

    df["business_parking"] = df["business_parking"].apply(summarize_parking)

    # 5. dietary_restrictions
    def summarize_dietary(entry):
        if not isinstance(entry, dict):
            return "Unknown"
        restrictions = [k.replace("-", " ").capitalize() for k, v in entry.items() if v]
        return ", ".join(restrictions) if restrictions else "None"

    df["dietary_restrictions"] = df["dietary_restrictions"].apply(summarize_dietary)

    # 6. dogs_allowed
    df["dogs_allowed"] = (
        df["dogs_allowed"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 7. drive_thru
    df["drive_thru"] = (
        df["drive_thru"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 8. good_for_dancing
    df["good_for_dancing"] = (
        df["good_for_dancing"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 9. good_for_kids
    df["good_for_kids"] = (
        df["good_for_kids"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 10. happy_hour
    df["happy_hour"] = (
        df["happy_hour"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 11. outdoor_seating
    df["outdoor_seating"] = (
        df["outdoor_seating"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 12. restaurants_reservations
    df["restaurants_reservations"] = (
        df["restaurants_reservations"]
        .map(
            {
                True: "Yes",
                "True": "Yes",
                False: "No",
                "False": "No",
                None: "Unknown",
                "None": "Unknown",
            }
        )
        .fillna("Unknown")
    )

    # 13. wifi
    df["wifi"] = (
        df["wifi"]
        .map(
            {
                "u'free'": "Free",
                "'free'": "Free",
                "u'no'": "No",
                "'no'": "No",
                "u'paid'": "Paid",
                "'paid'": "Paid",
                None: "Unknown",
            }
        )
        .fillna("Unknown")
    )

    return df


def filter_restaurant_columns(df):
    """
    Filter restaurant and review DataFrames to essential columns only.
    """
    cols_to_drop = [
        "address",
        "state",
        "postal_code",
        "latitude",
        "longitude",
        "attributes",
    ]

    df = df.drop(columns=cols_to_drop, errors="ignore")
    return df


def fix_city(df):
    print(f"Number of cities before fix: {len(df['city'].unique())}")
    to_replace = {
        "Tampa,Fl": "Tampa",
        "Tampa Florida": "Tampa",
        "Saintt Petersburg": "St. Petersburg",
        "Saint Petersburg": "St. Petersburg",
        "St Petersburg": "St. Petersburg",
        "St Pete": "St. Petersburg",
        "St.Petersburg": "St. Petersburg",
        "St Petersurg": "St. Petersburg",
        "Saint Petersburg Beach": "St. Pete Beach",
        "Saint Pete Beach": "St. Pete Beach",
        "St Pete Beach": "St. Pete Beach",
        "Saint Leo": "St. Leo",
        "Land O Lakes": "Land O' Lakes",
        "Land O'Lakes": "Land O' Lakes",
        "Redington Shore": "Redington Shores",
        "Town 'N' Country": "Town N Country",
        "Hernando Bch": "Hernando Beach",
    }

    df["city"] = df["city"].replace(to_replace)
    print(f"Number of cities after fix: {len(df['city'].unique())}")
    
    return df


if __name__ == "__main__":
    DEVICE = 0  # use GPU if available; set -1 for CPU
    zero_shot = pipeline(
        "zero-shot-classification", model="facebook/bart-large-mnli", device=DEVICE
    )
    print(" Zero-shot model loaded on device:", DEVICE)

    # set up hugging face authentication: export HF_TOKEN="your_token_here"
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable not set")

    login(token=hf_token)

    restaurant_df, review_df = load_and_clean()
    restaurant_cat_filtered_df = semantic_category_filtering(restaurant_df)
    restaurant_normalized_df = normalize_restaurant_data(restaurant_cat_filtered_df)
    review_cleaned_df = clean_reviews(review_df)
    attributes_restaurant_df = attributes_metadata(restaurant_normalized_df)
    filtered_restaurant_df = filter_restaurant_columns(attributes_restaurant_df)
    final_restaurant_df = fix_city(filtered_restaurant_df)

    print("Saving processed datasets locally...")

    final_restaurant_df.to_parquet(
        "data/processed/final_restaurants_FL.parquet", index=False
    )
    review_cleaned_df.to_parquet("data/processed/final_reviews_FL.parquet", index=False)

    print("Datasets saved successfully.")
