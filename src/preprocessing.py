import pandas as pd
import numpy as np

def load_data():
    # Load dataset
    df = pd.read_csv("data/raw/CarPrice_Assignment.csv")

    print("Dataset loaded successfully")
    print(df.head())

    # Extract brand from CarName
    if 'brand' not in df.columns:
        df['brand'] = df['CarName'].str.split().str[0]

    # ------------------------
    # Add professional features
    # ------------------------

    # 1. Age (simulate car age in years if no 'year' column)
    # You can later replace this with actual manufacture year if available
    df['age'] = np.random.randint(1, 15, size=len(df))

    # 2. Mileage (simulate realistic km)
    df['mileage'] = np.random.randint(10000, 200000, size=len(df))

    # 3. Ownership count (simulate 1-3 previous owners)
    df['ownership'] = np.random.choice([1, 2, 3], size=len(df))

    # 4. Accident history (categorical)
    df['accident_history'] = np.random.choice(
        ["No Accident", "Minor", "Major"], size=len(df), p=[0.7, 0.2, 0.1]
    )

    return df


def preprocess_data(df):
    # Remove missing values
    df = df.dropna()

    # Remove car_ID column (not useful for prediction)
    if "car_ID" in df.columns:
        df = df.drop(columns=["car_ID"])

    print("Data preprocessing completed")
    return df


if __name__ == "__main__":
    data = load_data()
    clean_data = preprocess_data(data)
    print("Final dataset shape:", clean_data.shape)
    print(clean_data.head())