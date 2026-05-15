import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st
import joblib
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image
from datetime import datetime
import random
import json
import plotly.graph_objects as go
import plotly.express as px

try:
    from groq import Groq
except:
    Groq = None

# ---------------- PAGE CONFIG (only once!) ----------------
st.set_page_config(page_title="RideFlow AI", layout="wide")
st.title("🚖 RideFlow AI Platform")

# ---------------- LOAD ALL MODELS ----------------
@st.cache_resource
def load_models():
    demand_model  = joblib.load("models/best_model.pkl")
    supply_model  = joblib.load("models/best_model_supply.pkl")
    cancel_model  = joblib.load("models/cancel_model.pkl")
    eta_model     = tf.keras.models.load_model("models/eta_lstm_model.keras")
    scaler_X      = joblib.load("models/eta_scaler_X.pkl")
    scaler_y      = joblib.load("models/eta_scaler_y.pkl")
    eta_features  = joblib.load("models/eta_features.pkl")
    hotspot_model = tf.keras.models.load_model("models/hotspot_pretrained_model.keras")
    driver_model  = tf.keras.models.load_model("models/mobilenetv2_driver_3class .keras")
    return (demand_model, supply_model, cancel_model,
            eta_model, scaler_X, scaler_y, eta_features,
            hotspot_model, driver_model)

(demand_model, supply_model, cancel_model,
 eta_model, scaler_X, scaler_y, eta_features,
 hotspot_model, driver_model) = load_models()

# ---------------- SIDEBAR ----------------
menu = st.sidebar.selectbox(
    "Select Module",
    [
        "Home",
        "Demand Prediction",
        "Supply Prediction",
        "Dynamic Pricing",
        "Cancellation Prediction",
        "ETA Prediction",
        "Driver Behaviour Detection",
        "Hotspot Detection",
        "RideBuddy Chatbot"
    ]
)

# ---------------- HOME ----------------
if menu == "Home":
    st.header("📊 RideFlow AI Overview")
    st.write("End-to-end Ride Booking AI System")

# ---------------- DEMAND ----------------
elif menu == "Demand Prediction":
    st.header("📈 Demand Prediction")

    hour         = st.slider("Hour", 0, 23)
    driver_active = st.number_input("Active Drivers", value=100)
    zone         = st.selectbox("Pickup Zone", ["Anna Nagar", "OMR", "Porur", "T Nagar"])
    traffic      = st.selectbox("Traffic", ["low", "medium", "high"])
    weather      = st.selectbox("Weather", ["clear", "rainy", "cloudy"])

    X = pd.DataFrame(
        np.zeros((1, len(demand_model.feature_names_in_))),
        columns=demand_model.feature_names_in_
    )
    if "hour"          in X.columns: X["hour"]          = hour
    if "driver_active" in X.columns: X["driver_active"] = driver_active
    for col in [f"pickup_zone_{zone}", f"traffic_{traffic}", f"weather_{weather}"]:
        if col in X.columns: X[col] = 1

    prediction = demand_model.predict(X)[0]
    st.success(f"Predicted Ride Demand: {int(prediction)}")

# ---------------- SUPPLY ----------------
elif menu == "Supply Prediction":
    st.header("🚕 Driver Supply")

    hour          = st.slider("Hour", 0, 23, key="s_hour")
    driver_active = st.number_input("Active Drivers", value=100, key="s_driver")
    zone          = st.selectbox("Pickup Zone", ["Anna Nagar", "OMR", "Porur", "T Nagar"], key="s_zone")

    X = pd.DataFrame(
        np.zeros((1, len(supply_model.feature_names_in_))),
        columns=supply_model.feature_names_in_
    )
    if "hour"          in X.columns: X["hour"]          = hour
    if "driver_active" in X.columns: X["driver_active"] = driver_active
    zone_col = f"pickup_zone_{zone}"
    if zone_col in X.columns: X[zone_col] = 1

    prediction = supply_model.predict(X)[0]
    st.success(f"Available Drivers: {int(prediction)}")

# ---------------- PRICING ----------------
elif menu == "Dynamic Pricing":
    st.header("💰 Dynamic Pricing")

    demand   = st.number_input("Demand", value=120)
    supply   = st.number_input("Supply", value=80)
    fare     = st.number_input("Base Fare", value=300)
    surge    = min(max(demand / max(supply, 1), 1), 3)
    new_price = fare * surge

    st.success(f"Surge: {surge:.2f}x")
    st.success(f"New Price: ₹{new_price:.0f}")

# ---------------- CANCELLATION ----------------
elif menu == "Cancellation Prediction":
    st.header("❌ Cancellation Prediction")

    eta     = st.number_input("ETA", value=10)
    fare    = st.number_input("Fare", value=200)
    surge   = st.number_input("Surge", value=1.2)
    rating  = st.slider("Driver Rating", 1.0, 5.0, 4.0)
    traffic = st.selectbox("Traffic", ["low", "medium", "high"], key="cancel")

    X = pd.DataFrame(
        np.zeros((1, len(cancel_model.feature_names_in_))),
        columns=cancel_model.feature_names_in_
    )
    for col, val in {"ETA": eta, "fare_price": fare, "surge_multiplier": surge, "driver_rating": rating}.items():
        if col in X.columns: X[col] = val
    traffic_col = f"traffic_{traffic}"
    if traffic_col in X.columns: X[traffic_col] = 1

    prob = cancel_model.predict_proba(X)[0][1]
    st.success(f"Cancellation Probability: {prob:.2%}")

# ---------------- ETA PREDICTION ----------------
elif menu == "ETA Prediction":
    st.header("⏱ ETA Prediction")

    distance = st.number_input("Distance (km)", min_value=0.1, value=5.0)
    hour     = st.slider("Hour", 0, 23, 12)
    traffic  = st.selectbox("Traffic", ["low", "medium", "high"])
    weather  = st.selectbox("Weather", ["clear", "cloudy", "rainy"])
    zone     = st.selectbox("Pickup Zone", ["Anna Nagar", "OMR", "Porur", "T Nagar"])

    X = pd.DataFrame(np.zeros((1, len(eta_features))), columns=eta_features)
    if "distance_km" in X.columns: X["distance_km"] = distance
    if "hour"        in X.columns: X["hour"]        = hour
    for col in [f"traffic_{traffic}", f"weather_{weather}", f"pickup_zone_{zone}"]:
        if col in X.columns: X[col] = 1

    X_scaled = scaler_X.transform(X)
    X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
    pred     = eta_model.predict(X_scaled, verbose=0)
    eta_pred = scaler_y.inverse_transform(pred)[0][0]

    st.success(f"Predicted ETA: {eta_pred:.2f} minutes")

# ---------------- DRIVER BEHAVIOUR ----------------
elif menu == "Driver Behaviour Detection":
    st.header("🚗 Driver Behaviour Detection")

    # Corrected mapping — update after retraining by checking printed class order
    CLASS_NAMES = {
        0: "📱 Phone Using",
        1: "⚠️ Rash Driving",
        2: "✅ Safe Driving"
    }

    def preprocess_image(img: Image.Image) -> np.ndarray:
        img       = img.convert("RGB")
        img       = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)  # applies [-1,1] scaling
        # NOTE: new model does NOT have preprocess inside it
        # preprocess is now in ImageDataGenerator during training
        return img_array

    st.markdown("Upload a driver image to detect behaviour")

    uploaded_file = st.file_uploader(
        "Upload Driver Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📷 Uploaded Image")
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True)
        with col2:
            st.subheader("🔍 Prediction Result")
            with st.spinner("Analyzing..."):
                processed       = preprocess_image(img)
                predictions     = driver_model.predict(processed, verbose=0)
                predicted_class = int(np.argmax(predictions[0]))
                confidence      = float(predictions[0][predicted_class]) * 100
            label = CLASS_NAMES[predicted_class]
            st.markdown(f"### {label}")
            st.markdown(f"**Confidence: {confidence:.1f}%**")
            st.markdown("#### All Class Probabilities:")
            for cls_idx, cls_name in CLASS_NAMES.items():
                prob = float(predictions[0][cls_idx]) * 100
                st.progress(prob / 100, text=f"{cls_name}: {prob:.1f}%")
    else:
        st.info("👆 Please upload an image to get started")
        c1, c2, c3 = st.columns(3)
        with c1: st.info("✅ **Safe Driving**\nDriver focused, hands on wheel")
        with c2: st.warning("📱 **Phone Using**\nDriver using phone while driving")
        with c3: st.error("⚠️ **Rash Driving**\nAggressive or dangerous driving")

# ---------------- HOTSPOT DETECTION ----------------
elif menu == "Hotspot Detection":
    st.header("🔥 Hotspot Detection")

    zone             = st.selectbox("Pickup Zone", ["Anna Nagar", "OMR", "Porur", "T Nagar"])
    hour             = st.slider("Hour", 0, 23, 12)
    predicted_demand = st.number_input("Predicted Demand", min_value=0, value=100)
    traffic          = st.selectbox("Traffic Level", ["low", "medium", "high"])
    weather          = st.selectbox("Weather", ["clear", "cloudy", "rainy"])

    score = 0
    if predicted_demand > 150: score += 3
    elif predicted_demand > 80: score += 2
    else: score += 1
    if hour in [8, 9, 10, 17, 18, 19, 20]: score += 2
    if traffic == "high": score += 2
    elif traffic == "medium": score += 1
    if weather == "rainy": score += 2
    elif weather == "cloudy": score += 1

    hotspot = "High 🔴" if score >= 7 else "Medium 🟡" if score >= 4 else "Low 🟢"
    st.success(f"Hotspot Level: {hotspot}")
    st.write(f"**Pickup Zone:** {zone}")
    st.write(f"**Hour:** {hour} | **Traffic:** {traffic} | **Weather:** {weather}")
    st.write(f"**Predicted Demand:** {predicted_demand}")

# ---------------- RIDEBUDDY CHATBOT ----------------
elif menu == "RideBuddy Chatbot":

    st.markdown("""
    <style>
        .chat-message { padding:1rem; border-radius:10px; margin-bottom:1rem; }
        .user-message { background:linear-gradient(135deg,#667eea,#764ba2); color:white; margin-left:20%; }
        .bot-message  { background:white; color:#333; margin-right:20%; border-left:4px solid #667eea; }
    </style>
    """, unsafe_allow_html=True)

    @st.cache_resource
    def init_groq_client():
        try:
            api_key = os.environ.get("GROQ_API_KEY", "")
            if api_key:
                return Groq(api_key=api_key)
            return None
        except:
            return None

    groq_client = init_groq_client()
    zones = ['Anna Nagar', 'OMR', 'Porur', 'T Nagar', 'Tambaram', 'Velachery']

    # Session state init
    if 'messages'       not in st.session_state: st.session_state.messages       = [{"role":"assistant","content":"Hello! I'm RideBuddy 🚕 Type 'help' to see what I can do!"}]
    if 'active_ride'    not in st.session_state: st.session_state.active_ride    = None
    if 'booking_stage'  not in st.session_state: st.session_state.booking_stage  = None
    if 'booking_pickup' not in st.session_state: st.session_state.booking_pickup = None

    def predict_demand(hour, zone):
        peak_morning = [8, 9, 10]
        peak_evening = [17, 18, 19, 20]
        late_night   = [22, 23, 0, 1, 2]
        if hour in peak_morning:   d = 0.75
        elif hour in peak_evening: d = 0.85
        elif hour in late_night:   d = 0.25
        else:                      d = 0.50
        if zone in ['OMR', 'T Nagar', 'Velachery']: d = min(d + 0.1, 0.95)
        return {'score': round(d, 3), 'percentage': f"{d*100:.0f}%",
                'level': 'High' if d >= 0.6 else 'Medium' if d >= 0.3 else 'Low',
                'surge': 1.5 if d >= 0.8 else 1.3 if d >= 0.6 else 1.1 if d >= 0.4 else 1.0}

    def predict_supply(hour, zone):
        drivers = 4 if hour in [8,9,10,17,18,19,20] else 8
        if zone in ['Porur', 'Tambaram']: drivers = max(drivers - 1, 1)
        return {'drivers_available': drivers,
                'level': 'High' if drivers >= 10 else 'Medium' if drivers >= 5 else 'Low'}

    def get_response(user_input):
        u = user_input.lower().strip()
        if u in ['book a ride', 'book ride', 'book']:
            st.session_state.booking_stage = 'pickup'
            return f"Sure! Where would you like to be picked up?\n\nAvailable zones: {', '.join(zones)}"

        if st.session_state.booking_stage == 'pickup':
            matched = next((z for z in zones if z.lower() in u), None)
            if matched:
                st.session_state.booking_pickup = matched
                st.session_state.booking_stage  = 'destination'
                return f"Great! Pickup from {matched}. Where would you like to go?"
            return f"Please choose from: {', '.join(zones)}"

        if st.session_state.booking_stage == 'destination':
            pickup = st.session_state.booking_pickup
            h      = datetime.now().hour
            d      = predict_demand(h, pickup)
            s      = predict_supply(h, pickup)
            ride   = {"ride_id": f"RIDE{random.randint(1000,9999)}", "pickup": pickup,
                      "destination": user_input, "driver": f"Driver{random.randint(100,999)}",
                      "eta": random.randint(3, 8), "fare": int(100 + 50 * d['surge']), "status": "assigned"}
            st.session_state.active_ride   = ride
            st.session_state.booking_stage = None
            st.session_state.booking_pickup = None
            return (f"✅ **Ride booked!**\n🚗 ID: {ride['ride_id']}\n👤 Driver: {ride['driver']}\n"
                    f"⏱️ ETA: {ride['eta']} min\n💰 Fare: ₹{ride['fare']}\n"
                    f"📊 Demand: {d['percentage']} | 🚕 Available: {s['drivers_available']}")

        if 'track' in u or 'where is' in u:
            if st.session_state.active_ride:
                r = st.session_state.active_ride
                return f"📍 Driver {r['driver']} is on the way! ETA: {r['eta']} min"
            return "No active ride. Type 'book a ride'!"

        if 'cancel' in u:
            if st.session_state.active_ride:
                rid = st.session_state.active_ride['ride_id']
                st.session_state.active_ride = None
                return f"❌ Ride {rid} cancelled. No charges applied."
            return "No active ride to cancel."

        if 'status' in u:
            if st.session_state.active_ride:
                r = st.session_state.active_ride
                return (f"📋 **{r['status'].upper()}**\nID: {r['ride_id']}\n"
                        f"Driver: {r['driver']}\nETA: {r['eta']} min\nFare: ₹{r['fare']}")
            return "No active ride."

        if 'demand' in u:
            zone = next((z for z in zones if z.lower() in u), 'T Nagar')
            h    = datetime.now().hour
            d    = predict_demand(h, zone)
            s    = predict_supply(h, zone)
            fig  = go.Figure(go.Indicator(
                mode="gauge+number", value=d['score']*100,
                title={'text': f"Demand – {zone}"},
                gauge={'axis':{'range':[0,100]}, 'bar':{'color':'#667eea'},
                       'steps':[{'range':[0,30],'color':'lightgreen'},
                                 {'range':[30,60],'color':'yellow'},
                                 {'range':[60,100],'color':'orange'}]}))
            st.plotly_chart(fig, key=f"gauge_{zone}_{h}")
            return (f"📊 **{zone} Demand:** {d['percentage']} ({d['level']})\n"
                    f"Surge: {d['surge']}x | Drivers: {s['drivers_available']}")

        if any(w in u for w in ['price','fare','cost']):
            zone = next((z for z in zones if z.lower() in u), 'T Nagar')
            d    = predict_demand(datetime.now().hour, zone)
            distances = [2, 5, 10, 15]
            fares_list = [int((40 + x*15) * d['surge']) for x in distances]
            fig = go.Figure(data=[go.Bar(x=[f"{x} km" for x in distances], y=fares_list, marker_color='#667eea')])
            fig.update_layout(title=f"Fares from {zone}", xaxis_title="Distance", yaxis_title="Fare (₹)")
            st.plotly_chart(fig, key=f"fare_{zone}")
            return f"💰 **{zone} Pricing** | Surge: {d['surge']}x\nEstimated: ₹{fares_list[1]}–₹{fares_list[2]} (5–10 km)"

        if 'help' in u:
            return ("🔧 **Commands:**\n• `book a ride` – Book\n• `track` – Track ride\n"
                    "• `status` – Ride status\n• `cancel` – Cancel\n"
                    "• `demand in [zone]` – Check demand\n• `price from [zone]` – Fare estimate")

        if groq_client:
            try:
                r = groq_client.chat.completions.create(
                    model="llama3-8b-8192",
                    messages=[
                        {"role":"system","content":"You are RideBuddy, a helpful ride assistant. Keep responses concise."},
                        {"role":"user","content":user_input}
                    ],
                    max_tokens=150
                )
                return r.choices[0].message.content
            except:
                pass
        return random.choice([
            "Try 'book a ride', 'demand in OMR', or 'help' to see all commands!",
            "I can book rides and predict demand. Type 'help' for commands.",
        ])

    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Live Dashboard")
        h = datetime.now().hour
        c1, c2 = st.columns(2)
        with c1:
            d = predict_demand(h, "T Nagar")
            st.metric("📈 Demand", d['percentage'])
        with c2:
            s = predict_supply(h, "T Nagar")
            st.metric("🚕 Drivers", s['drivers_available'])
        st.markdown("---")
        if st.button("📱 Book Ride",    use_container_width=True): st.session_state.messages.append({"role":"user","content":"book a ride"}); st.rerun()
        if st.button("📍 Track Ride",   use_container_width=True): st.session_state.messages.append({"role":"user","content":"track"});      st.rerun()
        if st.button("💰 Check Prices", use_container_width=True): st.session_state.messages.append({"role":"user","content":"price in T Nagar"}); st.rerun()
        if st.button("🗑️ Clear Chat",  use_container_width=True): st.session_state.messages = [{"role":"assistant","content":"Chat cleared! 🚕"}]; st.rerun()

    # Chat display
    for msg in st.session_state.messages:
        css = "user-message" if msg["role"] == "user" else "bot-message"
        who = "You" if msg["role"] == "user" else "🚕 RideBuddy"
        st.markdown(f'<div class="chat-message {css}"><b>{who}:</b><br>{msg["content"]}</div>', unsafe_allow_html=True)

    if st.session_state.active_ride:
        r = st.session_state.active_ride
        st.info(f"**🚗 Active Ride** | ID: {r['ride_id']} | Driver: {r['driver']} | ETA: {r['eta']} min | Fare: ₹{r['fare']}")

    user_input = st.chat_input("Type your message here...")
    if user_input:
        st.session_state.messages.append({"role":"user","content":user_input})
        with st.spinner("🤔 Thinking..."):
            resp = get_response(user_input)
        st.session_state.messages.append({"role":"assistant","content":resp})
        st.rerun()