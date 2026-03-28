import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

from preprocessing import load_data, preprocess_data


def train_models():

    # ------------------------
    # Load and preprocess dataset
    # ------------------------
    df = load_data()
    df = preprocess_data(df)

    # ------------------------
    # Separate features and target
    # ------------------------
    X = df.drop("price", axis=1)
    y = df["price"]

    # ------------------------
    # Convert categorical variables to numeric
    # ------------------------
    X = pd.get_dummies(X)

    # Save feature columns for prediction stage
    joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

    # ------------------------
    # Split dataset
    # ------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training models...")

    # ------------------------
    # Linear Regression
    # ------------------------
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # ------------------------
    # Random Forest
    # ------------------------
    rf_model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    rf_model.fit(X_train, y_train)

    # ------------------------
    # Gradient Boosting
    # ------------------------
    gb_model = GradientBoostingRegressor(
        random_state=42
    )
    gb_model.fit(X_train, y_train)

    # ------------------------
    # Predictions on Test Set
    # ------------------------
    lr_pred = lr_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)
    gb_pred = gb_model.predict(X_test)

    # ------------------------
    # Ensemble Prediction
    # ------------------------
    ensemble_pred = (
        0.4 * rf_pred +
        0.4 * gb_pred +
        0.2 * lr_pred
    )

    # ------------------------
    # Calculate RMSE
    # ------------------------
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))

    print("Model RMSE:", rmse)

    # ------------------------
    # Save RMSE
    # ------------------------
    joblib.dump(rmse, "models/model_rmse.pkl")

    # ------------------------
    # Save trained models
    # ------------------------
    joblib.dump(lr_model, "models/linear_regression.pkl")
    joblib.dump(rf_model, "models/random_forest.pkl")
    joblib.dump(gb_model, "models/gradient_boosting.pkl")

    print("Models trained and saved successfully!")


if __name__ == "__main__":
    train_models()