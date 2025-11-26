import pandas as pd

def check_missing_columns(csv_path: str):
    df = pd.read_csv(csv_path)
    missing_counts = df.isna().sum()

    if (missing_counts > 0).any():
        print("Missing values found:")
        for col, cnt in missing_counts.items():
            if cnt > 0:
                print(f"- {col}: {cnt}")
    else:
        print("No missing values detected.")

if __name__ == "__main__":

    # NODES
    # Restaurant
    print("Checking Restaurant Nodes")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/node_restaurant.csv")
    print("=" * 50)

    # Review
    print("Checking Review Nodes")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/node_review.csv")
    print("=" * 50)

    # Location
    print("Checking Location Nodes")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/node_location.csv")
    print("=" * 50)

    # Category
    print("Checking Category Nodes")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/node_category.csv")
    print("=" * 50)


    # EDGES
    # Restaurant --> Category
    print("Checking Restaurant --> Category Edges")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/edge_restaurant_category.csv")
    print("=" * 50)


    # Restaurant --> Location
    print("Checking Restaurant --> Location Edges")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/edge_restaurant_location.csv")
    print("=" * 50)


    # Restaurant --> Review
    print("Checking Restaurant --> Review Edges")
    check_missing_columns("/home/surigo/Projects/yelp-graphrag/neo4j-yelp/import/edge_restaurant_review.csv")
    print("=" * 50)