import streamlit as st
import numpy as np
import pandas as pd
import joblib

price_model   = joblib.load("knn_model.pkl")
cluster_model = joblib.load("kmeans_model.pkl")
scaler        = joblib.load("scaler.pkl")
columns       = joblib.load("columns_.pkl")   # clean column list saved alongside models

# IQR upper cap learned from training data (carat > 2.0 was capped during training)
CARAT_MAX = 2.0

st.set_page_config(page_title="💎 Diamond Predictor", layout="wide")
st.title("💎 Diamond Price & Market Segment Predictor")
st.subheader("Enter Diamond Details")

col1, col2 = st.columns(2)
with col1:
    carat = st.number_input("Carat",      min_value=0.1, max_value=2.0, step=0.1, value=0.5)
    depth = st.number_input("Depth (%)",  min_value=40.0, max_value=80.0, value=61.5)
    table = st.number_input("Table (%)",  min_value=40.0, max_value=100.0, value=57.0)
with col2:
    x       = st.number_input("Length (x mm)", min_value=0.1, value=5.0)
    y       = st.number_input("Width  (y mm)", min_value=0.1, value=5.0)
    z       = st.number_input("Depth  (z mm)", min_value=0.1, value=3.1)
    cut     = st.selectbox("Cut",     ["Fair", "Good", "Very Good", "Premium", "Ideal"])
    color   = st.selectbox("Color",   ["D", "E", "F", "G", "H", "I", "J"])
    clarity = st.selectbox("Clarity", ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"])


def carat_category(raw_carat):
    """Applied to raw carat BEFORE log1p, matching training preprocessing."""
    if raw_carat < 0.5:    return 'Light'
    elif raw_carat <= 1.5: return 'Medium'
    else:                  return 'Heavy'


def preprocess(carat, depth, table, x, y, z, cut, color, clarity):
    carat = min(carat, CARAT_MAX)          # apply same IQR cap as training
    cat   = carat_category(carat)          # categorise before log1p

    # log1p transforms — matching notebook
    ct = np.log1p(carat)
    xt = np.log1p(x)
    yt = np.log1p(y)
    zt = np.log1p(z)

    row = pd.DataFrame([{
        'carat':           ct,
        'depth':           depth,
        'table':           table,
        'x':               xt,
        'y':               yt,
        'z':               zt,
        'volume':          xt * yt * zt,
        'dimension_ratio': (xt + yt) / (2 * zt),
        'carat_category':  cat,
        'cut':             cut,
        'color':           color,
        'clarity':         clarity,
    }])

    row = pd.get_dummies(row, drop_first=True)
    row = row.reindex(columns=columns, fill_value=0)
    return row


col3, col4 = st.columns(2)

with col3:
    if st.button("Predict Price 💰"):
        row    = preprocess(carat, depth, table, x, y, z, cut, color, clarity)
        row_sc = scaler.transform(row)
        # Target was log1p(price_inr) → inverse is expm1
        pred   = np.expm1(price_model.predict(row_sc)[0])
        st.success(f"💰 Predicted Price: ₹{pred:,.2f}")
        if carat >= CARAT_MAX:
            st.warning("⚠️ Carat was capped at 2.0 (training data limit).")

with col4:
    if st.button("Predict Market Segment 🧠"):
        row       = preprocess(carat, depth, table, x, y, z, cut, color, clarity)
        row_sc    = scaler.transform(row)
        cluster   = cluster_model.predict(row_sc)[0]

        cluster_names = {
            0: "Mid-range Balanced Diamonds ⚖️",
            1: "Affordable Small Diamonds 💰",
            2: "Premium Heavy Diamonds 💎",
        }
        st.success(f"📊 Cluster: {cluster}")
        st.info(f"🏷️ Segment: {cluster_names.get(cluster, 'Unknown')}")
