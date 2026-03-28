import joblib
import numpy as np
import pandas as pd

# load trained models
lr_model = joblib.load("models/linear_regression.pkl")
rf_model = joblib.load("models/random_forest.pkl")
gb_model = joblib.load("models/gradient_boosting.pkl")

# load training feature structure
feature_columns = joblib.load("models/feature_columns.pkl")


def ensemble_predict(X):

    # convert to dummy variables
    X = pd.get_dummies(X)

    # align columns
    X = X.reindex(columns=feature_columns, fill_value=0)

    # model predictions
    lr_pred = lr_model.predict(X)
    rf_pred = rf_model.predict(X)
    gb_pred = gb_model.predict(X)

    # ensemble prediction
    final_prediction = (
        0.3 * lr_pred +
        0.4 * rf_pred +
        0.3 * gb_pred
    )

    return final_prediction, lr_pred, rf_pred, gb_pred


if __name__ == "__main__":

    sample = pd.DataFrame({
        "symboling":[3],
        "wheelbase":[88.6],
        "carlength":[168.8],
        "carwidth":[64.1],
        "carheight":[48.8],
        "curbweight":[2548],
        "enginesize":[130],
        "boreratio":[3.47],
        "stroke":[2.68],
        "compressionratio":[9],
        "horsepower":[111],
        "peakrpm":[5000],
        "citympg":[21],
        "highwaympg":[27]
    })

    prediction, lr, rf, gb = ensemble_predict(sample)

    print("Final Ensemble Prediction:", prediction)