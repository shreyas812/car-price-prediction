import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
from textblob import TextBlob
import plotly.express as px
import matplotlib.pyplot as plt
import os, sys

# ------------------------
# Page Config
# ------------------------
st.set_page_config(page_title="Explainable AI-Based Used Car Resale Price Prediction System", layout="wide")

# ------------------------
# Advanced Styling & Animations
# ------------------------
st.markdown("""
<style>

/* ===== GLOBAL BACKGROUND ===== */
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: #e2e8f0;
    font-family: 'Inter', sans-serif;
}

/* ===== MAIN TITLE ===== */
h2 {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8, #6366f1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
 
/* ===== METRIC CARD (PRICE) ===== */
.big-card {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 10px 30px rgba(0,0,0,0.6);
    margin-bottom: 20px;
    animation: fadeIn 0.8s ease-in-out;
}

.big-price {
    font-size: 48px;
    font-weight: bold;
    color: #22c55e;
}

/* ===== EXPANDERS ===== */
.stExpander {
    background-color: rgba(255,255,255,0.85);
    padding: 10px 15px;
    border-radius: 12px;
    box-shadow: 0px 5px 15px rgba(0,0,0,0.2);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.stExpander:hover {
    transform: translateY(-3px);
    box-shadow: 0px 10px 20px rgba(0,0,0,0.25);
}

/* ===== BUTTON ===== */
.stButton button {
    background: linear-gradient(90deg, #6366f1, #22c55e);
    border: none;
    color: white;
    font-weight: 600;
    border-radius: 10px;
    padding: 12px 24px;
    transition: 0.3s;
}

.stButton button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(99,102,241,0.6);
}

/* ===== METRIC MINI CARDS ===== */
.metric-card {
    background: rgba(30,41,59,0.6);
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0 5px 15px rgba(0,0,0,0.4);
}

/* ===== ANIMATION ===== */
@keyframes fadeIn {
    from {opacity: 0; transform: translateY(10px);}
    to {opacity: 1; transform: translateY(0);}
}

</style>
""", unsafe_allow_html=True)
# ------------------------ Session State Initialization ------------------------
if "history" not in st.session_state:
    st.session_state.history = []
# ------------------------
# Load Dataset & Models
# ------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from preprocessing import load_data, preprocess_data

df = load_data()
df = preprocess_data(df)
df['brand'] = df['CarName'].str.split().str[0]

rf_model = joblib.load("models/random_forest.pkl")
gb_model = joblib.load("models/gradient_boosting.pkl")
lr_model = joblib.load("models/linear_regression.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
rmse = joblib.load("models/model_rmse.pkl")
ensemble_weights = [0.4, 0.4, 0.2]

rf_explainer = shap.TreeExplainer(rf_model)

# ------------------------
# Helper Functions
# ------------------------
def preprocess_input(input_dict):
    df_input = pd.DataFrame([input_dict])
    df_input = pd.get_dummies(df_input)
    df_input = df_input.reindex(columns=feature_columns, fill_value=0)
    return df_input

def predict_ensemble(X):
    rf_pred = rf_model.predict(X)[0]
    gb_pred = gb_model.predict(X)[0]
    lr_pred = max(0, lr_model.predict(X)[0])
    final_price = (
        ensemble_weights[0]*rf_pred +
        ensemble_weights[1]*gb_pred +
        ensemble_weights[2]*lr_pred
    )
    return final_price, (rf_pred, gb_pred, lr_pred)

def get_condition_score(text):
    return TextBlob(text).sentiment.polarity if text.strip() else 0

def get_confidence_label(ensemble_preds):
    preds = np.array(ensemble_preds)
    agreement = 1 - (preds.max() - preds.min()) / preds.mean()
    if agreement > 0.9:
        return "High"
    elif agreement > 0.7:
        return "Medium"
    else:
        return "Low"

def generate_explanation(X, shap_values, ensemble_preds, final_price, condition_score, rmse,
                         market_mean, deal_status, insight_msg, confidence_score,
                         risk_level, future_price, demand_label, verdict):
    lower = max(0, final_price - rmse)
    upper = final_price + rmse

    shap_vals = shap_values.values[0]
    features = X.columns
    shap_df = pd.DataFrame({"feature": features, "impact": shap_vals})

    top_positive = shap_df[shap_df["impact"] > 0].sort_values(by="impact", ascending=False).head(3)
    top_negative = shap_df[shap_df["impact"] < 0].sort_values(by="impact").head(3)

    pos_features = ", ".join(top_positive["feature"].tolist())
    neg_features = ", ".join(top_negative["feature"].tolist())

    sentiment_label = "good" if condition_score > 0 else "average" if condition_score == 0 else "poor"
 # 1. Deal-based opening
    if "Underpriced" in deal_status:
        opening = f"This vehicle is priced at ₹{final_price:,.0f}, which is below market levels and represents a strong value opportunity."
    elif "Overpriced" in deal_status:
        opening = f"The vehicle is priced at ₹{final_price:,.0f}, which is higher than the market average and may require negotiation."
    else:
        opening = f"The vehicle is priced at ₹{final_price:,.0f}, aligning closely with current market expectations."

    # 2. Risk text
    if "High" in risk_level:
        risk_text = "However, the vehicle carries higher ownership risk due to age, mileage, or accident history."
    elif "Moderate" in risk_level:
        risk_text = "The vehicle presents a moderate risk profile that should be evaluated carefully."
    else:
        risk_text = "The vehicle shows a low-risk ownership profile."

    # 3. Demand text
    if "High" in demand_label:
        demand_text = "This model currently has strong demand in the market."
    elif "Low" in demand_label:
        demand_text = "Market demand for this vehicle is relatively low."
    else:
        demand_text = "The vehicle has moderate demand in the market."

    # 4. Final verdict tone
    if "Excellent" in verdict:
        closing = "Overall, this is a highly attractive deal."
    elif "Not Recommended" in verdict:
        closing = "Overall, this deal may not be financially advisable."
    else:
        closing = "Overall, this deal requires balanced consideration."

    explanation = f"""
{opening}

The expected price range is between ₹{lower:,.0f} and ₹{upper:,.0f}, considering model uncertainty.

Key value-driving factors include {pos_features}, while factors like {neg_features} reduce the price.

The vehicle condition is assessed as {sentiment_label}, which has a moderate impact on valuation.

From a value perspective, {insight_msg.lower()}.

The deal score is {confidence_score}/100, reflecting overall competitiveness.

{risk_text}

The projected value after one year is ₹{future_price:,.0f}, indicating depreciation trends.

{demand_text}

{closing}
"""

    return explanation, top_positive, top_negative
# ------------------------
# Decision Intelligence Functions (ADD HERE)
# ------------------------
def get_market_stats(similar_df):
    market_mean = similar_df['price'].mean()
    market_std = similar_df['price'].std()
    return market_mean, market_std


def evaluate_deal(pred_price, market_mean, market_std):
    z_score = (pred_price - market_mean) / (market_std + 1e-5)

    if z_score > 1:
        return "Overpriced ❌ | Above Market Trend 📈"
    elif z_score < -1:
        return "Underpriced ✅ | Value Buy 💎"
    else:
        return "Fair Amount ⚖️ | Market Equilibrium 🔄"


def get_negotiation_range(pred_price, market_mean, market_std):
    lower = min(pred_price, market_mean) - 0.5 * market_std
    upper = max(pred_price, market_mean) + 0.5 * market_std
    return max(0, lower), upper


def generate_recommendation(deal_status):
    if "Underpriced" in deal_status:
        return "Good Deal 💰 | Worth Buying 👍"
    
    elif "Overpriced" in deal_status:
        return "Expensive ⚠️ | Try to Negotiate 🤝"
    
    else:
        return "Fair Price ⚖️ | Decent Deal 👍"
# ------------------------
# Sidebar Inputs
# ------------------------
with st.sidebar.expander("Car Specifications", expanded=True):
    brand = st.selectbox("Brand", sorted(df['brand'].unique()), help="Select the car brand")
    model = st.selectbox("Car Model", df[df['brand']==brand]['CarName'].unique(), help="Select exact car model")
    fueltype = st.selectbox("Fuel Type", df['fueltype'].unique(), help="Fuel type: Petrol/Diesel/CNG etc.")
    aspiration = st.selectbox("Aspiration", df['aspiration'].unique(), help="Aspiration type (Turbo/Std)")
    carbody = st.selectbox("Car Body", df['carbody'].unique())
    drivewheel = st.selectbox("Drive Wheel", df['drivewheel'].unique())
    enginetype = st.selectbox("Engine Type", df['enginetype'].unique())
    cylindernumber = st.selectbox("Cylinder Number", df['cylindernumber'].unique())
    fuelsystem = st.selectbox("Fuel System", df['fuelsystem'].unique())

with st.sidebar.expander("Vehicle Condition"):
    condition_notes = st.text_area("Condition Notes", help="Describe scratches, dents, or wear.")

with st.sidebar.expander("Technical Specs"):
    enginesize = st.slider("Engine Size", int(df['enginesize'].min()), int(df['enginesize'].max()), int(df['enginesize'].median()))
    horsepower = st.slider("Horsepower", int(df['horsepower'].min()), int(df['horsepower'].max()), int(df['horsepower'].median()))
    peakrpm = st.slider("Peak RPM", int(df['peakrpm'].min()), int(df['peakrpm'].max()), int(df['peakrpm'].median()))
    citympg = st.slider("City MPG", int(df['citympg'].min()), int(df['citympg'].max()), int(df['citympg'].median()))
    highwaympg = st.slider("Highway MPG", int(df['highwaympg'].min()), int(df['highwaympg'].max()), int(df['highwaympg'].median()))
    boreratio = st.slider("Bore Ratio", float(df['boreratio'].min()), float(df['boreratio'].max()), float(df['boreratio'].median()))
    stroke = st.slider("Stroke", float(df['stroke'].min()), float(df['stroke'].max()), float(df['stroke'].median()))
    compressionratio = st.slider("Compression Ratio", float(df['compressionratio'].min()), float(df['compressionratio'].max()), float(df['compressionratio'].median()))
    curbweight = st.slider("Curb Weight", int(df['curbweight'].min()), int(df['curbweight'].max()), int(df['curbweight'].median()))

with st.sidebar.expander("Advanced Features"):
    if "age" not in df.columns:
        df['age'] = np.random.randint(1, 15, len(df))
    if "mileage" not in df.columns:
        df['mileage'] = np.random.randint(5000, 200000, len(df))
    if "ownership" not in df.columns:
        df['ownership'] = np.random.randint(1, 4, len(df))

    age = st.slider("Car Age (years)", 0, 30, 5)         # min 0 years, max 30, default 5
    mileage = st.slider("Mileage (km)", 0, 500000, 50000) # min 0 km, max 500k, default 50k
    ownership = st.selectbox("Ownership Count", sorted(df['ownership'].unique()))
    accident_history = st.selectbox("Accident History", ["No Accident", "Minor", "Major"])

# ------------------------
# Main Layout
# ------------------------
st.markdown(
    "<h2 style='font-size:40px;'>Explainable AI-Based Used Car Resale Price Prediction System</h2>",
    unsafe_allow_html=True
)
if st.button("Predict Resale Price"):
    input_dict = {
        "brand": brand,
        "CarName": model,
        "fueltype": fueltype,
        "aspiration": aspiration,
        "carbody": carbody,
        "drivewheel": drivewheel,
        "enginetype": enginetype,
        "cylindernumber": cylindernumber,
        "fuelsystem": fuelsystem,
        "age": age,
        "mileage": mileage,
        "ownership": ownership,
        "accident_history": accident_history,
        "enginesize": enginesize,
        "horsepower": horsepower,
        "peakrpm": peakrpm,
        "citympg": citympg,
        "highwaympg": highwaympg,
        "boreratio": boreratio,
        "stroke": stroke,
        "compressionratio": compressionratio,
        "curbweight": curbweight
    }

    X = preprocess_input(input_dict)
    final_price, ensemble_preds = predict_ensemble(X)
    condition_score = get_condition_score(condition_notes)
    adjusted_price = final_price * (1 + max(min(condition_score*0.05, 0.15), -0.15))
    confidence_label = get_confidence_label(ensemble_preds)
    
    shap_values = rf_explainer(X)
   
    # ------------------------
    # Display Main Prediction
    st.subheader("Predicted Resale Price")
    st.markdown(f"<h1 style='color:#4CAF50; font-size:50px;'>{adjusted_price:,.0f} ₹</h1>", unsafe_allow_html=True)
    st.write(f"Confidence Level: **{confidence_label}**")
    st.write(f"Confidence Interval: ₹{max(0, adjusted_price-rmse):,.0f} – ₹{adjusted_price+rmse:,.0f}")
# ------------------------
# AI Insights Section (Inside Predict Button)
# ------------------------
    st.subheader("AI Insights")
    
# 1️⃣ Condition Sentiment Analysis
    sentiment_label = "Positive" if condition_score > 0 else "Neutral" if condition_score == 0 else "Negative"
    st.markdown(f"""
    **Vehicle Condition Sentiment:** {condition_score:.2f} → **{sentiment_label}**
    - Positive sentiment → price may increase  
    - Negative sentiment → price may decrease
    """)

# 2️⃣ Comparable AI Suggestions (Similarity Ranking)
    numeric_features = ['enginesize', 'horsepower', 'age', 'mileage', 'curbweight', 'citympg', 'highwaympg']
    input_vector = X[numeric_features].iloc[0].values  # from preprocessed input

# Compute similarity (negative Euclidean distance)
    df['similarity_score'] = df[numeric_features].apply(lambda row: -np.linalg.norm(row.values - input_vector), axis=1)
    top_similar = df.sort_values(by='similarity_score', ascending=False).head(5)
    # ------------------------
# Decision Intelligence Logic (ADD HERE)
# ------------------------
    market_mean, market_std = get_market_stats(top_similar)

    deal_status = evaluate_deal(adjusted_price, market_mean, market_std)

    neg_low, neg_high = get_negotiation_range(adjusted_price, market_mean, market_std)

    recommendation = generate_recommendation(deal_status)

    # ------------------------
# Additional User-Centric Insights (ADD HERE)
# ------------------------

# 1. Value Insight (saving / overpaying)
    price_diff = adjusted_price - market_mean
    if price_diff < 0:
        insight_msg = f"You are saving ₹{abs(price_diff):,.0f} 💰"
    else:
        insight_msg = f"You may be overpaying ₹{price_diff:,.0f} ⚠️"

# 2. Deal Score (0–100)
    confidence_score = max(0, 100 - abs((adjusted_price - market_mean) / (market_std + 1e-5)) * 50)
    confidence_score = min(100, round(confidence_score))

# 3. Risk Level (based on inputs)
    risk = 0
    if age > df['age'].median(): risk += 1
    if mileage > df['mileage'].median(): risk += 1
    if accident_history != "No Accident": risk += 1

    risk_level = ["Low 🟢", "Moderate 🟡", "High 🔴"][min(risk, 2)]

# 4. Future Price (1-year projection)
    depreciation_rate = df['price'].pct_change().abs().mean()
    future_price = adjusted_price * (1 - depreciation_rate)

# 5. Demand Indicator
    demand_score = len(df[df['brand'] == brand]) / len(df)

    if demand_score > 0.05:
        demand_label = "High Demand 🔥"
    elif demand_score > 0.02:
        demand_label = "Moderate Demand 👍"
    else:
        demand_label = "Low Demand 📉"

# 6. Final Verdict
    if "Underpriced" in deal_status and risk_level.startswith("Low"):
        verdict = "Excellent Deal — Highly Recommended 🚀"
    elif "Overpriced" in deal_status:
        verdict = "Not Recommended — Price Too High ❌"
    else:
        verdict = "Proceed with Caution ⚖️"
    explanation_text, top_positive, top_negative = generate_explanation(
    X, shap_values, ensemble_preds, adjusted_price, condition_score, rmse,
    market_mean, deal_status, insight_msg, confidence_score,
    risk_level, future_price, demand_label, verdict
)

    # ------------------------
# Smart Decision Insights (ADD HERE)
# ------------------------
    with st.expander("🧠 Smart Decision Insights", expanded=True):
        st.markdown("<h3 style='color:grey;'>📊 Deal Status</h3>", unsafe_allow_html=True)
        st.success(f"{deal_status}")

        st.markdown("<h3 style='color:grey;'>🧠 Recommendation </h3>", unsafe_allow_html=True)
        st.info(f"{recommendation}")

        st.markdown("<h3 style='color:grey;'>💸 Value Insight</h3>", unsafe_allow_html=True)
        st.info(insight_msg)

        st.markdown("<h3 style='color:grey;'>📈 Market Position</h3>", unsafe_allow_html=True)
        st.write(f"Negotiation Range: ₹{neg_low:,.0f} – ₹{neg_high:,.0f}")

        st.markdown("<h3 style='color:grey;'>🔮 Future Outlook</h3>", unsafe_allow_html=True)
        st.write(f"1-Year Expected Price: ₹{future_price:,.0f}")
        st.write(f"Demand: {demand_label}")

        st.markdown("<h3 style='color:grey;'>🧾 Final Verdict</h3>", unsafe_allow_html=True)
        st.success(verdict)
    st.markdown("**Top 5 Comparable Cars (AI Ranking):**")
    st.dataframe(top_similar[['CarName','fueltype','enginesize','horsepower','age','mileage','price','similarity_score']])

# 3️⃣ Visual AI Insights
    st.markdown("**Feature Importance & Price Distribution:**")


    with st.expander("Price Distribution"):
        fig_dist = px.histogram(df[df['brand']==brand], x="price", nbins=20)
        fig_dist.add_vline(x=adjusted_price, line_color="red", line_dash="dash", annotation_text="Your Prediction")
        st.plotly_chart(fig_dist, use_container_width=True, key="plot_price_dist")  # ✅ add unique key
    # ------------------------
    # SHAP Feature Importance
    with st.expander("Top Value Factors"):
        fig_shap = px.bar(
            pd.concat([top_positive, top_negative]),
            x="impact", y="feature", orientation="h",
            color=pd.concat([top_positive, top_negative])["impact"],
            color_continuous_scale="Viridis",
            title="Impact of Features on Price"
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    # ------------------------
    # Comparable Cars
    with st.expander("Comparable Cars"):
        similar = df[df['brand']==brand].sort_values(by='price', ascending=False).head(5)
        st.dataframe(similar[['CarName','fueltype','enginesize','horsepower','age','mileage','price']])

    # ------------------------
    # Price Distribution
    # with st.expander("Price Distribution", expanded=True):
    #     fig_price_dist = px.histogram(df[df['brand']==brand], x="price", nbins=20,
    #                                   title="Price Distribution of Similar Cars")
    #     fig_price_dist.add_vline(x=adjusted_price, line_color="red", line_dash="dash", annotation_text="Your Prediction")
    #     st.plotly_chart(fig_price_dist, use_container_width=True)

    # ------------------------
    # Professional Explanation
    with st.expander("Prediction Explanation"):
        st.markdown(explanation_text)
        
        # ------------------------ CSV Download ------------------------
# After computing adjusted_price and confidence_label
        current_pred_df = pd.DataFrame([{
            "Brand": brand,
            "Model": model,
            "Predicted Price": adjusted_price,
            "Confidence": confidence_label
        }])

        st.download_button(
            label="Download Prediction CSV",
            data=current_pred_df.to_csv(index=False),
            file_name="current_prediction.csv",
            mime="text/csv",
            key="download_current"
        )

  