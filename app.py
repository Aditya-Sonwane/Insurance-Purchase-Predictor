import json

import joblib
import streamlit as st

import train
from src.model import GENDER, METRICS_PATH, MODEL_PATH, MODEL_VERSION, VEHICLE_AGE, band, predict_interest

st.set_page_config(page_title="Insurance Purchase Predictor", page_icon="🛡️", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff}
.card.low{background:linear-gradient(135deg,#475569,#94a3b8)}
.card.medium{background:linear-gradient(135deg,#b45309,#fbbf24)}
.card.high{background:linear-gradient(135deg,#047857,#34d399)}
.card .big{font-size:2.6rem;font-weight:700;line-height:1.15}
.card .sub{opacity:.95}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about two minutes)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_info()
stats = info["feature_stats"]

st.title("🛡️ Insurance Purchase Predictor")
st.write("Enter a customer's details to see how likely they are to buy a vehicle insurance policy.")

with st.form("form"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 100, int(stats["age"]["median"]), 1)
    gender = c2.selectbox("Gender", GENDER)
    vehicle_age = c1.selectbox("Vehicle age", VEHICLE_AGE, index=1)
    premium = c2.number_input("Annual premium paid today (₹)", 2000, 600000, int(stats["annual_premium"]["median"]),
                              500, help="What the customer pays per year for their current (health) policy.")
    damage = c1.radio("Vehicle damaged in the past", ["No", "Yes"], horizontal=True)
    insured = c2.radio("Already has vehicle insurance", ["No", "Yes"], horizontal=True)
    go = st.form_submit_button("Predict", type="primary")

if go:
    if (not stats["annual_premium"]["p01"] <= premium <= stats["annual_premium"]["p99"]
            or not stats["age"]["min"] <= age <= stats["age"]["max"]):
        st.warning("These details are unusual compared with the customers the model has seen, "
                   "so the result is less reliable.")
    p = predict_interest(model, {"age": age, "annual_premium": premium, "gender": gender,
                                 "vehicle_age": vehicle_age, "vehicle_damage": damage,
                                 "previously_insured": insured})
    b = band(p, info["band_cuts"])
    title, text = {
        "low": ("Unlikely to buy", "This customer looks like those who usually decline."),
        "medium": ("Might buy", "This customer shares traits with some who bought."),
        "high": ("Likely to buy", "This customer looks like many who bought. Worth a call."),
    }[b]
    st.markdown(f'<div class="card {b}"><div class="sub">{title}</div>'
                f'<div class="big">{p * 100:.0f}% chance of buying</div>'
                f'<div class="sub">{text}</div></div>', unsafe_allow_html=True)
    actual = info["bands"][b]["actual_rate"]
    st.markdown(f'<p class="note">Based on {info["rows"]:,} past customers of an Indian insurer, of whom '
                f'{info["interested_rate"] * 100:.0f}% bought. Among held-out customers in this group, '
                f'{actual * 100:.0f}% did buy. An estimate to prioritise outreach, not a certainty.</p>',
                unsafe_allow_html=True)
