# Generate CSV's for Neo4j Knowledge Graph Creation
import pandas as pd
import json
import uuid

"""
def clean_embedding(arr):
    if arr is None:
        return ""
    if isinstance(arr, list):
        return ";".join(str(float(x)) for x in arr)
    # If stored as numpy-text string: "[1.0 2.0 ...]"
    s = str(arr).replace("[", "").replace("]", "").replace("\n", " ")
    numbers = [x for x in s.split(" ") if x.strip() != ""]
    return ";".join(numbers)
"""


def import_data():
    restaurant = pd.read_parquet("data/processed/final_restaurants_FL.parquet")
    print("Restaurant Data Loaded...")

    review = pd.read_parquet("data/processed/final_reviews_FL.parquet")
    review_embeddings = pd.read_parquet(
        "data/embeddings/final_reviews_with_all_columns.parquet",
        columns=["review_id", "embedding"],
    )
    print("Review Data Loaded...")

    review["text"] = review["text"].astype(str).str.replace("\n", " ")
    review["text"] = review["text"].str.replace('"', "'")
    print("Review Text Cleaned...")

    review = review.merge(review_embeddings, on="review_id", how="left")
    print("Embeddings Merged...")
    #    review["embedding"] = review["embedding"].apply(clean_embedding) commented out since function no longer in use
    #    review["embedding"] = review["embedding"].apply(
    #        lambda arr: "[" + ",".join(str(x) for x in arr) + "]"
    #    )
    review["embedding"] = review["embedding"].apply(lambda x: ";".join(map(str, x)))
    print("Embeddings Cleaned...")

    review["date"] = pd.to_datetime(review["date"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    print("Date Formatted...")

    return restaurant, review


def nodes_edges(restaurant, review):
    # separate reviews
    edge_restaurant_review = review[["business_id", "review_id"]]
    edge_restaurant_review = edge_restaurant_review.rename(
        columns={
            "business_id": "restaurant_id:START_ID(Restaurant-ID)",
            "review_id": "review_id:END_ID(Review-ID)",
        }
    )
    edge_restaurant_review[":TYPE"] = "HAS_REVIEW"

    print("Created Review & Restaurant Edge...")

    review = review.drop(columns=["user_id", "business_id"])
    node_review = review.rename(
        columns={
            "review_id": "review_id:ID(Review-ID)",
            "stars": "stars:float",
            "useful": "useful:int",
            "funny": "funny:int",
            "cool": "cool:int",
            "date": "date:datetime",
            "text_len": "text_len:int",
            "embedding": "embedding:float[]",
            "text": "text:string",
            "text_tip": "text_tip:string",
        }
    )
    node_review[":LABEL"] = "Review"

    print("Created Review Node...")

    # separate location
    location = (
        restaurant["city"]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
        .to_frame(name="city")
    )
    location["city_id"] = [uuid.uuid4().hex for _ in range(len(location))]
    tmp = restaurant[["business_id", "city"]]
    edge_restaurant_location = tmp.merge(location, on="city", how="left")
    edge_restaurant_location = edge_restaurant_location[["business_id", "city_id"]]
    edge_restaurant_location = edge_restaurant_location.rename(
        columns={
            "business_id": "restaurant_id:START_ID(Restaurant-ID)",
            "city_id": "city_id:END_ID(Location-ID)",
        }
    )
    edge_restaurant_location[":TYPE"] = "IN_CITY"

    print("Created Location & Restaurant Edge...")

    node_location = location.rename(columns={"city_id": "location_id:ID(Location-ID)"})
    node_location[":LABEL"] = "Location"

    print("Created Location Node...")

    # separate category
    tmp = restaurant.explode("categories")
    category = (
        tmp["categories"]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
        .to_frame(name="category")
    )
    category["category_id"] = [uuid.uuid4().hex for _ in range(len(category))]
    edge_restaurant_category = tmp.merge(
        category, left_on="categories", right_on="category", how="left"
    )
    edge_restaurant_category = edge_restaurant_category[["business_id", "category_id"]]
    edge_restaurant_category = edge_restaurant_category.rename(
        columns={
            "business_id": "restaurant_id:START_ID(Restaurant-ID)",
            "category_id": "category_id:END_ID(Category-ID)",
        }
    )
    edge_restaurant_category[":TYPE"] = "HAS_CATEGORY"
    edge_restaurant_category = edge_restaurant_category.dropna(
        subset=["category_id:END_ID(Category-ID)"]
    )

    print("Created Category & Restaurant Edge...")

    node_category = category.rename(
        columns={"category_id": "category_id:ID(Category-ID)"}
    )
    node_category[":LABEL"] = "Category"

    print("Created Category Node...")

    # restaurant
    restaurant = restaurant.drop(columns="city")
    restaurant = restaurant.drop(columns="categories")

    dict_columns = [
        "hours",
        "alcohol",
        "best_nights",
        "business_parking",
        "dietary_restrictions",
    ]

    for col in dict_columns:
        if col in restaurant.columns:
            restaurant[col] = restaurant[col].apply(
                lambda x: json.dumps(x) if isinstance(x, dict) else str(x)
            )

    if "is_open" in restaurant.columns:
        restaurant["is_open"] = restaurant["is_open"].astype(str).str.lower()

    node_restaurant = restaurant.rename(
        columns={
            "business_id": "restaurant_id:ID(Restaurant-ID)",
            "stars": "stars:float",
            "review_count": "review_count:float",
            "is_open": "is_open:boolean",
            "name": "name:string",
            "hours": "hours:string",
            "alcohol": "alcohol:string",
            "best_nights": "best_nights:string",
            "accepts_credit_cards": "accepts_credit_cards:string",
            "business_parking": "business_parking:string",
            "dietary_restrictions": "dietary_restrictions:string",
            "dogs_allowed": "dogs_allowed:string",
            "drive_thru": "drive_thru:string",
            "good_for_dancing": "good_for_dancing:string",
            "good_for_kids": "good_for_kids:string",
            "happy_hour": "happy_hour:string",
            "outdoor_seating": "outdoor_seating:string",
            "restaurants_reservations": "restaurants_reservations:string",
            "wifi": "wifi:string",
        }
    )
    node_restaurant[":LABEL"] = "Restaurant"

    print("Created Restaurant Node...")

    # output dataframes
    return (
        node_restaurant,
        node_review,
        edge_restaurant_review,
        node_location,
        edge_restaurant_location,
        node_category,
        edge_restaurant_category,
    )


def save_data(
    node_restaurant,
    node_review,
    edge_restaurant_review,
    node_location,
    edge_restaurant_location,
    node_category,
    edge_restaurant_category,
):
    print("Saving Data...")

    node_restaurant.to_csv("data/processed/node_restaurant.csv", index=False, quoting=1)
    print("Restaurant node saved...")
    node_review.to_csv("data/processed/node_review.csv", index=False, quoting=1)
    print("Review node saved...")
    edge_restaurant_review.to_csv(
        "data/processed/edge_restaurant_review.csv", index=False, quoting=1
    )
    print("Review to restaurant edge saved...")
    node_location.to_csv("data/processed/node_location.csv", index=False, quoting=1)
    print("Location node saved...")
    edge_restaurant_location.to_csv(
        "data/processed/edge_restaurant_location.csv", index=False, quoting=1
    )
    print("Location to restaurant edge saved...")
    node_category.to_csv("data/processed/node_category.csv", index=False, quoting=1)
    print("Category node saved...")
    edge_restaurant_category.to_csv(
        "data/processed/edge_restaurant_category.csv", index=False, quoting=1
    )
    print("Category to restaurant edge saved...")


if __name__ == "__main__":
    restaurant, review = import_data()
    (
        node_restaurant,
        node_review,
        edge_restaurant_review,
        node_location,
        edge_restaurant_location,
        node_category,
        edge_restaurant_category,
    ) = nodes_edges(restaurant, review)
    save_data(
        node_restaurant,
        node_review,
        edge_restaurant_review,
        node_location,
        edge_restaurant_location,
        node_category,
        edge_restaurant_category,
    )

    print("Complete")
