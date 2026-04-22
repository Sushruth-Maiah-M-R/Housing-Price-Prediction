# utils/preprocess.py

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------
# Load Dataset
# --------------------------------
def load_data(path="data/USA_Housing.csv"):
    df = pd.read_csv(path)
    return df


# --------------------------------
# Clean Dataset
# --------------------------------
def clean_data(df):
    
    # Remove duplicates
    df = df.drop_duplicates()

    # Remove missing values
    df = df.dropna()

    return df


# --------------------------------
# Select Features and Target
# --------------------------------
def get_features_target(df):

    X = df[
        [
            "Avg. Area Income",
            "Avg. Area House Age",
            "Avg. Area Number of Rooms",
            "Avg. Area Number of Bedrooms",
            "Area Population"
        ]
    ]

    y = df["Price"]

    return X, y


# --------------------------------
# Train Test Split
# --------------------------------
def split_data(X, y, test_size=0.2):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# --------------------------------
# Full Pipeline
# --------------------------------
def prepare_data():

    df = load_data()

    df = clean_data(df)

    X, y = get_features_target(df)

    return split_data(X, y)