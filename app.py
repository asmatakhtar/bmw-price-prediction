from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# Page configuration and lightweight professional theme
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="BMW Price Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bmw-blue: #0b67d1;
        --bmw-navy: #07111f;
        --ink: #111827;
        --muted: #6b7280;
        --surface: rgba(255, 255, 255, 0.94);
        --border: #e8edf5;
    }

    html, body, [class*="css"] {
        font-family: "Manrope", "Segoe UI", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 80% 5%, rgba(38, 132, 255, 0.10), transparent 24rem),
            linear-gradient(145deg, #f5f8fc 0%, #edf3fa 100%);
    }

    .main .block-container {
        max-width: 1320px;
        padding: 1.3rem 2.5rem 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(175deg, #09111d 0%, #12233a 58%, #173653 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] * { color: #f7f9fc; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(255,255,255,0.16) !important;
        border-radius: 10px !important;
        color: white !important;
    }

    .hero {
        position: relative;
        overflow: hidden;
        min-height: 155px;
        border-radius: 24px;
        padding: 34px 38px;
        margin-bottom: 20px;
        color: white;
        background:
            linear-gradient(105deg, rgba(5, 18, 35, 0.98) 0%, rgba(11, 76, 135, 0.92) 58%, rgba(21, 116, 180, 0.78) 100%),
            url("https://images.unsplash.com/photo-1555215695-3004980ad54e?auto=format&fit=crop&w=1600&q=80") center 58%/cover;
        box-shadow: 0 18px 42px rgba(30, 69, 112, 0.16);
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 260px;
        height: 260px;
        right: -80px;
        top: -110px;
        border-radius: 50%;
        border: 40px solid rgba(255,255,255,0.07);
    }

    .hero-kicker {
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        opacity: 0.82;
        font-weight: 800;
    }

    .hero h1 {
        position: relative;
        z-index: 1;
        margin: 7px 0 5px;
        font-size: 2.45rem;
        line-height: 1.08;
        letter-spacing: -0.035em;
    }

    .hero p {
        position: relative;
        z-index: 1;
        margin: 0;
        font-size: 1rem;
        opacity: 0.88;
    }

    [data-testid="stTabs"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 10px 16px 18px;
        box-shadow: 0 12px 32px rgba(42, 67, 96, 0.07);
    }

    [data-baseweb="tab-list"] { gap: 8px; }
    [data-baseweb="tab"] {
        border-radius: 10px;
        height: 46px;
        padding: 0 18px;
    }

    [data-testid="stTab"] {
        background: #f5f7fb;
        border-radius: 12px;
        margin: 4px 0 12px;
        border: 1px solid #edf1f6;
    }

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stNumberInput"] div[data-baseweb="input"] {
        background: #fff;
        border-radius: 12px;
        border-color: #dfe6ef;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #ffffff, #f4f8fc);
        border: 1px solid #e4ebf4;
        border-radius: 18px;
        padding: 20px;
        box-shadow: 0 10px 26px rgba(43, 71, 107, 0.08);
    }

    [data-testid="stButton"] button {
        height: 52px;
        border-radius: 13px;
        border: 0;
        font-weight: 800;
        letter-spacing: 0.01em;
        background: linear-gradient(135deg, #0c67d4, #114a85);
        box-shadow: 0 10px 22px rgba(12, 103, 212, 0.24);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    [data-testid="stButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 28px rgba(12, 103, 212, 0.30);
    }

    [data-testid="stExpander"] {
        border-radius: 14px;
        border: 1px solid var(--border);
        background: white;
    }

    .segment-low { color: #16803c; }
    .segment-mid { color: #a06a00; }
    .segment-high { color: #b42318; }

    @media (max-width: 700px) {
        .main .block-container { padding: 1rem; }
        .hero { min-height: 140px; padding: 26px 24px; }
        .hero h1 { font-size: 1.75rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Feature schema
# -----------------------------------------------------------------------------
FEATURE_NAMES: List[str] = [
    # 16 numeric / mapped fields
    "car_id",
    "year",
    "engine_size",
    "horsepower",
    "fuel_type",
    "transmission",
    "drivetrain",
    "mileage_km",
    "fuel_consumption_l_per_100km",
    "co2_emissions_g_km",
    "doors",
    "seats",
    "body_type",
    "owner_count",
    "accident_history",
    "service_history",

    # Model one-hot columns
    "model_3 Series",
    "model_5 Series",
    "model_7 Series",
    "model_X1",
    "model_X3",
    "model_X5",
    "model_X7",
    "model_Z4",
    "model_i3",
    "model_i4",
    "model_i7",

    # Country one-hot columns
    "country_sold_Germany",
    "country_sold_Italy",
    "country_sold_Netherlands",
    "country_sold_Spain",
    "country_sold_Turkey",
    "country_sold_UK",
    "country_sold_USA",

    # Color one-hot columns
    "color_blue",
    "color_grey",
    "color_red",
    "color_silver",
    "color_white",

    # Engine-size category indicators are omitted because the saved model has 39 features.
]

FUEL_MAP = {"electric": 0, "petrol": 1, "diesel": 2, "hybrid": 3}
TRANSMISSION_MAP = {"automatic": 0, "manual": 1}
DRIVETRAIN_MAP = {"AWD": 0, "FWD": 1, "RWD": 2}
BODY_MAP = {"sedan": 0, "suv": 1, "hatchback": 2, "convertible": 3, "coupe": 4}
ACCIDENT_MAP = {"no": 0, "yes": 1}
SERVICE_MAP = {"full": 0, "partial": 1, "none": 2}


@st.cache_resource

def load_model(model_path: str) -> Any:
    """Load and cache the trained XGBoost model."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file was not found: {path}")

    with path.open("rb") as file:
        model = pickle.load(file)

    if not hasattr(model, "predict"):
        raise TypeError("The loaded object does not expose a predict() method.")
    return model


def engine_category(engine_size: float) -> str:
    """Apply the same engine-size categorization used during model training."""
    if engine_size <= 1.5:
        return "1.5L Inline-3"
    if engine_size <= 2.0:
        return "2.0L Inline-4"
    if engine_size <= 3.0:
        return "3.0L Inline-6"
    if engine_size <= 4.4:
        return "4.4L V8"
    return "High-Displacement V8/V12"


def build_feature_frame(model: Any, inputs: Dict[str, Any]) -> pd.DataFrame:
    """Build a 1-row numeric DataFrame in the model's expected sequence."""
    data = {name: 0 for name in FEATURE_NAMES}

    data.update(
        {
            "car_id": inputs["car_id"],
            "year": inputs["year"],
            "engine_size": inputs["engine_size"],
            "horsepower": inputs["horsepower"],
            "fuel_type": FUEL_MAP[inputs["fuel_type"]],
            "transmission": TRANSMISSION_MAP[inputs["transmission"]],
            "drivetrain": DRIVETRAIN_MAP[inputs["drivetrain"]],
            "mileage_km": inputs["mileage_km"],
            "fuel_consumption_l_per_100km": inputs["fuel_consumption"],
            "co2_emissions_g_km": inputs["co2"],
            "doors": inputs["doors"],
            "seats": inputs["seats"],
            "body_type": BODY_MAP[inputs["body_type"]],
            "owner_count": inputs["owner_count"],
            "accident_history": ACCIDENT_MAP[inputs["accident_history"]],
            "service_history": SERVICE_MAP[inputs["service_history"]],

            f"model_{inputs['model']}": 1,
            f"country_sold_{inputs['country']}": 1,
            f"color_{inputs['color'].lower()}": 1,
        }
    )

    category = engine_category(inputs["engine_size"])
    category_column = f"EngineSize_category_{category}"
    if category_column in data:
        data[category_column] = 1

    # Prefer exact names recorded by the trained model, which prevents order drift.
    model_names = getattr(model, "feature_names_in_", None)
    if model_names is not None:
        names = list(model_names)
        frame = pd.DataFrame([[data.get(name, 0) for name in names]], columns=names)
    else:
        expected_count = int(getattr(model, "n_features_in_", len(FEATURE_NAMES)))

        # XGBoost models trained on an ndarray often have no feature-name metadata.
        # The fallback preserves the notebook feature order and safely handles 39+ fields.
        if expected_count == len(FEATURE_NAMES):
            names = FEATURE_NAMES
        elif expected_count < len(FEATURE_NAMES):
            names = FEATURE_NAMES[:expected_count]
        else:
            names = FEATURE_NAMES + [f"extra_feature_{i}" for i in range(expected_count - len(FEATURE_NAMES))]

        frame = pd.DataFrame([[data.get(name, 0) for name in names]], columns=names)

    return frame


def predict_price(model: Any, frame: pd.DataFrame) -> float:
    """Run prediction and return a non-negative price."""
    prediction = model.predict(frame)
    value = float(np.asarray(prediction).reshape(-1)[0])
    return max(value, 0.0)


# -----------------------------------------------------------------------------
# Header and sidebar configuration
# -----------------------------------------------------------------------------
st.markdown("<div class='hero'><div class='hero-kicker'>BMW Market Analytics</div><h1>Price Intelligence</h1><p>AI-powered valuation dashboard using an optimized XGBoost regressor</p></div>", unsafe_allow_html=True)

with st.sidebar:
    st.title("⚙️ Configuration")
    st.caption("Prediction setup")

    model_file = st.text_input(
        "Model file",
        value="xgboost_best_model.pkl",
        help="The model is resolved relative to this app.py file.",
    )

    st.divider()
    st.subheader("Raw data settings")
    car_id = st.number_input("Car ID", min_value=1, max_value=1_000_000, value=10001, step=1)
    show_feature_preview = st.toggle("Show feature preview", value=False)


# -----------------------------------------------------------------------------
# Load model safely
# -----------------------------------------------------------------------------
model_path = Path(__file__).resolve().parent / model_file

try:
    model = load_model(str(model_path))
except FileNotFoundError as exc:
    st.error("Model file missing")
    st.write(str(exc))
    st.info("Place `xgboost_best_model.pkl` beside `app.py`, then refresh the page.")
    st.stop()
except Exception as exc:
    st.error("Unable to load the model")
    st.exception(exc)
    st.stop()


# -----------------------------------------------------------------------------
# Main input tabs
# -----------------------------------------------------------------------------
general_tab, performance_tab, market_tab = st.tabs(
    ["General Specs", "Performance", "History & Market"]
)

with general_tab:
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Vehicle identity")
        model_name = st.selectbox("Model", ["3 Series", "5 Series", "7 Series", "X1", "X3", "X5", "X7", "Z4", "i3", "i4", "i7"])
        year = st.slider("Year", min_value=2005, max_value=2025, value=2022, step=1)
        body_type = st.selectbox("Body Type", ["sedan", "suv", "hatchback", "convertible", "coupe"])
        color = st.selectbox("Color", ["blue", "grey", "red", "silver", "white"])

    with right:
        st.subheader("Powertrain")
        engine_size = st.slider("Engine Size (L)", min_value=0.0, max_value=5.0, value=2.0, step=0.1)
        st.caption(f"Detected category: **{engine_category(engine_size)}**")
        fuel_type = st.selectbox("Fuel Type", ["electric", "petrol", "diesel", "hybrid"])
        transmission = st.selectbox("Transmission", ["automatic", "manual"])
        drivetrain = st.selectbox("Drivetrain", ["AWD", "FWD", "RWD"])

with performance_tab:
    left, right = st.columns(2, gap="large")

    with left:
        horsepower = st.number_input("Horsepower", min_value=100, max_value=700, value=300, step=10)
        mileage_km = st.number_input("Mileage (km)", min_value=0, max_value=300_000, value=50_000, step=1_000)

    with right:
        fuel_consumption = st.number_input(
            "Fuel Consumption (L/100 km)", min_value=0.0, max_value=25.0, value=7.5, step=0.1
        )
        co2 = st.number_input("CO₂ Emissions (g/km)", min_value=0, max_value=500, value=150, step=1)

    c1, c2 = st.columns(2)
    with c1:
        doors = st.slider("Doors", min_value=2, max_value=5, value=4, step=1)
    with c2:
        seats = st.slider("Seats", min_value=2, max_value=7, value=5, step=1)

with market_tab:
    left, right = st.columns(2, gap="large")

    with left:
        owner_count = st.slider("Owner Count", min_value=0, max_value=10, value=1, step=1)
        accident_history = st.selectbox("Accident History", ["no", "yes"])
        service_history = st.selectbox("Service History", ["full", "partial", "none"])

    with right:
        country = st.selectbox(
            "Country Sold",
            ["Germany", "Italy", "Netherlands", "Spain", "Turkey", "UK", "USA"],
        )
        st.info("Country, trim indicators, and market attributes are encoded automatically.")


inputs: Dict[str, Any] = {
    "car_id": int(car_id),
    "year": int(year),
    "engine_size": float(engine_size),
    "horsepower": int(horsepower),
    "fuel_type": fuel_type,
    "transmission": transmission,
    "drivetrain": drivetrain,
    "mileage_km": int(mileage_km),
    "fuel_consumption": float(fuel_consumption),
    "co2": int(co2),
    "doors": int(doors),
    "seats": int(seats),
    "body_type": body_type,
    "owner_count": int(owner_count),
    "accident_history": accident_history,
    "service_history": service_history,
    "model": model_name,
    "country": country,
    "color": color,
}

frame = build_feature_frame(model, inputs)

if show_feature_preview:
    with st.expander("Model feature preview"):
        st.write(f"Prepared shape: **{frame.shape[0]} row × {frame.shape[1]} features**")
        st.dataframe(frame, use_container_width=True)


# -----------------------------------------------------------------------------
# Prediction card
# -----------------------------------------------------------------------------
st.divider()

predict_col, spacer = st.columns([1, 2])
with predict_col:
    predict_clicked = st.button("Predict Market Price", type="primary", use_container_width=True)

if predict_clicked:
    try:
        price = predict_price(model, frame)

        low_range, high_range = 5_000.0, 150_000.0
        position = int(np.clip((price - low_range) / (high_range - low_range), 0, 1) * 100)

        if price < 35_000:
            segment = "Entry / Budget Range"
            segment_class = "segment-low"
        elif price < 75_000:
            segment = "Mid-Market Range"
            segment_class = "segment-mid"
        else:
            segment = "Premium / High-Value Range"
            segment_class = "segment-high"

        result_left, result_right = st.columns([1.15, 1], gap="large")

        with result_left:
            st.metric(label="Estimated BMW Price", value=f"${price:,.0f} USD")
            st.markdown(
                f"""
                <div style="margin-top:12px;padding:14px 16px;border-radius:14px;
                            background:#f7f9fc;border:1px solid #e6edf5;">
                    <div style="font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:#7b8794;">Market segment</div>
                    <div style="margin-top:5px;font-size:17px;font-weight:800;
                                color:{'#16803c' if price < 35000 else '#a06a00' if price < 75000 else '#b42318'};">
                        {segment}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with result_right:
            st.iframe(
                f"""
                <!doctype html>
                <html>
                <body style="margin:0;font-family:Manrope,Segoe UI,sans-serif;">
                <div style="height:220px;border-radius:18px;background:linear-gradient(145deg,#fff,#f4f8fc);
                            border:1px solid #e4ebf4;display:flex;flex-direction:column;align-items:center;
                            justify-content:center;box-shadow:0 10px 26px rgba(43,71,107,.08);">
                    <div id="gauge" style="--value:0%;width:150px;height:150px;border-radius:50%;
                         background:conic-gradient(from -90deg,#0b67d1 var(--value),#dde6f0 0);
                         display:grid;place-items:center;transition:--value 1.2s ease;position:relative;">
                        <div style="width:118px;height:118px;border-radius:50%;background:white;
                                    display:grid;place-items:center;text-align:center;">
                            <div><strong id="number" style="display:block;font-size:28px;color:#0c4f91;">0%</strong>
                            <span style="font-size:11px;color:#718096;text-transform:uppercase;letter-spacing:.08em;">of range</span></div>
                        </div>
                    </div>
                    <div style="margin-top:8px;font-size:12px;color:#718096;">Standard BMW range: $5K–$150K</div>
                </div>
                <script>
                    const target = {position};
                    const gauge = document.getElementById('gauge');
                    const number = document.getElementById('number');
                    let value = 0;
                    const timer = setInterval(() => {{
                        value += 1;
                        if (value >= target) {{ value = target; clearInterval(timer); }}
                        gauge.style.setProperty('--value', value + '%');
                        number.textContent = value + '%';
                    }}, 12);
                </script>
                </body>
                </html>
                """,
                height=225,
            )
    except Exception as exc:
        st.error("Prediction failed")
        st.exception(exc)
else:
    st.caption("Configure the vehicle details, then run the model prediction.")
