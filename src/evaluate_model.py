import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocessing import load_data, preprocess_data
from sklearn.model_selection import train_test_split
import pandas as pd
from ensemble_model import ensemble_predict
# load dataset
df = load_data()
df = preprocess_data(df)

# split features and target
X = df.drop("price", axis=1)
y = df["price"]

# convert categorical variables
X = pd.get_dummies(X)

# split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# load trained models
lr_model = joblib.load("models/linear_regression.pkl")
rf_model = joblib.load("models/random_forest.pkl")
gb_model = joblib.load("models/gradient_boosting.pkl")

models = {
    "Linear Regression": lr_model,
    "Random Forest": rf_model,
    "Gradient Boosting": gb_model
}

for name, model in models.items():

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("\nModel:", name)
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2 Score:", r2)

    # Evaluate Ensemble Model
ensemble_pred, _, _, _ = ensemble_predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
mae = mean_absolute_error(y_test, ensemble_pred)
r2 = r2_score(y_test, ensemble_pred)

print("\nModel: Ensemble Model")
print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)