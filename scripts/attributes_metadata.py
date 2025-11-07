import pandas as pd
import ast

df = pd.read_parquet("../data/processed/restaurants.parquet")


def parse_attributes(attr_str):
    try:
        return ast.literal_eval(attr_str)
    except Exception:
        return {}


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


def separate_attribute(df, attribute_key, new_column_name):
    df[new_column_name] = df["attributes"].apply(
        lambda d: d.get(attribute_key) if isinstance(d, dict) else None
    )


for attributes_to_separate, attribute_name in zip(
    attributes_to_separate, attribute_names
):
    separate_attribute(df, attributes_to_separate, attribute_name)

"""
df.to_csv("../data/processed/restaurants_with_separated_attributes.csv", index=False)
"""
