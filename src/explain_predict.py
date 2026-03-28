import shap 
import joblib
import pandas as pd
def explain_prediction(sample):

    # convert categorical data
    sample = pd.get_dummies(sample)

    # align columns
    sample = sample.reindex(columns=feature_columns, fill_value=0)

    # create SHAP explainer
    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(sample)

    # create visualization
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values,
        sample
    )

    # save explanation as HTML
    shap.save_html("prediction_explanation.html", force_plot)

    print("Explanation saved to prediction_explanation.html")

    #sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
