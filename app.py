import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

# ------------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
    --ink: #0f2a43;
    --muted: #5b6b7b;
    --line: #e2e8ee;
    --paper: #f5f7fa;
    --accent: #0e7c86;
    --accent-dark: #0a5c64;
    --risk: #c2410c;
    --risk-bg: #fff1e8;
    --safe: #15803d;
    --safe-bg: #e9f7ee;
}

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', sans-serif;
    color: var(--ink);
}
.stApp { background: var(--paper); }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }

/* Header */
.page-header {
    background: linear-gradient(120deg, #0f2a43 0%, #12435f 60%, #0e7c86 130%);
    border-radius: 14px;
    padding: 28px 34px;
    margin-bottom: 26px;
    color: #fff;
}
.page-header h1 { font-size: 28px; font-weight: 700; margin: 0 0 6px 0; color: #fff; letter-spacing: -0.01em; }
.page-header p  { margin: 0; font-size: 15px; color: #c9dbe8; }

/* Section cards: Streamlit bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff;
    border: 1px solid var(--line) !important;
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15, 42, 67, 0.04);
}
.card-title { font-size: 16px; font-weight: 600; margin: 0 0 2px 0; color: var(--ink); }
.card-sub   { font-size: 13px; color: var(--muted); margin: 0 0 14px 0; }

/* Inputs */
label, .stNumberInput label, .stSelectbox label, .stRadio label {
    font-size: 13px !important;
    font-weight: 500 !important;
    color: var(--ink) !important;
}
div[data-baseweb="input"], div[data-baseweb="select"] > div {
    border-radius: 8px !important;
    border-color: var(--line) !important;
    background: #fbfcfd !important;
}
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(14, 124, 134, 0.18) !important;
}

/* Primary button */
.stButton > button {
    width: 100%;
    height: 48px;
    border: none;
    border-radius: 10px;
    background: var(--accent);
    color: #fff;
    font-weight: 600;
    font-size: 15px;
    transition: background 0.15s ease;
}
.stButton > button:hover  { background: var(--accent-dark); color: #fff; }
.stButton > button:focus-visible { outline: 3px solid rgba(14, 124, 134, 0.4); outline-offset: 2px; }

/* Result panel */
.result-banner {
    border-radius: 12px;
    padding: 16px 18px;
    margin-top: 6px;
    font-size: 14px;
    line-height: 1.5;
}
.result-banner b { display: block; font-size: 16px; margin-bottom: 2px; }
.result-risk { background: var(--risk-bg); color: var(--risk); border: 1px solid #f6c9ae; }
.result-safe { background: var(--safe-bg); color: var(--safe); border: 1px solid #b9e3c8; }

.stat-row { display: flex; gap: 12px; margin-top: 14px; }
.stat {
    flex: 1;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px 14px;
    background: #fbfcfd;
}
.stat .k { font-size: 12px; color: var(--muted); }
.stat .v { font-size: 22px; font-weight: 700; color: var(--ink); }

.empty-state {
    text-align: center;
    padding: 56px 20px;
    color: var(--muted);
    font-size: 14px;
}
.empty-state .big { font-size: 15px; font-weight: 600; color: var(--ink); margin-bottom: 6px; }

.summary-table { width: 100%; font-size: 13px; border-collapse: collapse; margin-top: 16px; }
.summary-table td { padding: 7px 0; border-bottom: 1px solid var(--line); }
.summary-table td:first-child { color: var(--muted); }
.summary-table td:last-child  { text-align: right; font-weight: 500; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0f2a43; }
section[data-testid="stSidebar"] * { color: #dbe7f1 !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #fff !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15); }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Model loading
# ------------------------------------------------------------------
@st.cache_resource
def load_components():
    model = tf.keras.models.load_model("models/customer_churn_model.keras")
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    return model, scaler, feature_names


try:
    model, scaler, feature_names = load_components()
except Exception as exc:
    st.error(
        "The model files could not be loaded. Check that the `models/` folder "
        "contains `customer_churn_model.keras`, `scaler.pkl` and `feature_names.pkl`."
    )
    st.exception(exc)
    st.stop()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def gauge_svg(prob: float, threshold: float) -> str:
    """Semi-circular gauge drawn as inline SVG (no extra dependencies)."""
    import math

    prob = max(0.0, min(1.0, prob))
    cx, cy, r = 150, 140, 110
    color = "#c2410c" if prob >= threshold else "#0e7c86"

    def point(p):
        ang = math.pi * (1 - p)
        return cx + r * math.cos(ang), cy - r * math.sin(ang)

    x0, y0 = point(0)
    x1, y1 = point(prob)
    xe, ye = point(1)
    xt1, yt1 = cx + (r - 14) * math.cos(math.pi * (1 - threshold)), cy - (r - 14) * math.sin(math.pi * (1 - threshold))
    xt2, yt2 = cx + (r + 14) * math.cos(math.pi * (1 - threshold)), cy - (r + 14) * math.sin(math.pi * (1 - threshold))
    large = 0

    return f"""
<svg viewBox="0 0 300 170" width="100%" role="img" aria-label="Churn probability {prob*100:.1f} percent">
  <path d="M {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {xe:.1f} {ye:.1f}" fill="none" stroke="#e8edf2" stroke-width="18" stroke-linecap="round"/>
  <path d="M {x0:.1f} {y0:.1f} A {r} {r} 0 {large} 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{color}" stroke-width="18" stroke-linecap="round"/>
  <line x1="{xt1:.1f}" y1="{yt1:.1f}" x2="{xt2:.1f}" y2="{yt2:.1f}" stroke="#0f2a43" stroke-width="2"/>
  <text x="{cx}" y="{cy-18}" text-anchor="middle" font-size="40" font-weight="700" fill="#0f2a43" font-family="IBM Plex Sans, sans-serif">{prob*100:.1f}%</text>
  <text x="{cx}" y="{cy+6}" text-anchor="middle" font-size="12" fill="#5b6b7b" font-family="IBM Plex Sans, sans-serif">churn probability</text>
  <text x="{x0:.0f}" y="{cy+24}" text-anchor="middle" font-size="11" fill="#5b6b7b" font-family="IBM Plex Sans, sans-serif">0%</text>
  <text x="{xe:.0f}" y="{cy+24}" text-anchor="middle" font-size="11" fill="#5b6b7b" font-family="IBM Plex Sans, sans-serif">100%</text>
</svg>
"""


def card_header(title: str, sub: str = ""):
    st.markdown(
        f'<p class="card-title">{title}</p><p class="card-sub">{sub}</p>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏦 Churn Analytics")
    st.caption("Customer retention prediction")
    st.markdown("---")

    st.markdown("**Decision threshold**")
    threshold = st.slider(
        "Flag a customer as high risk at or above",
        min_value=0.30,
        max_value=0.90,
        value=0.60,
        step=0.05,
        help="Customers with a churn probability at or above this value are flagged as high risk.",
    )

    st.markdown("---")
    st.markdown("**About this tool**")
    st.caption(
        "An artificial neural network trained on bank customer records estimates "
        "how likely a customer is to leave. Use it to decide who needs a "
        "retention conversation first."
    )

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
<div class="page-header">
    <h1>Customer Churn Analytics</h1>
    <p>Enter a customer's details to estimate their risk of leaving the bank.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Layout: inputs on the left, results on the right
# ------------------------------------------------------------------
left, right = st.columns([1.25, 1], gap="large")

with left:
    with st.container(border=True):
        card_header("Customer profile", "Who the customer is")
        c1, c2 = st.columns(2)
        with c1:
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
        with c2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650)

    with st.container(border=True):
        card_header("Account details", "How the customer banks with you")
        c1, c2 = st.columns(2)
        with c1:
            tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=5)
            balance = st.number_input("Account balance", min_value=0.0, value=50000.0, step=1000.0)
        with c2:
            num_of_products = st.selectbox("Number of products", [1, 2, 3, 4])
            estimated_salary = st.number_input("Estimated salary", min_value=0.0, value=50000.0, step=1000.0)

    with st.container(border=True):
        card_header("Engagement", "How active the customer is")
        c1, c2 = st.columns(2)
        with c1:
            has_cr_card = st.radio("Has credit card?", ["Yes", "No"], horizontal=True)
        with c2:
            is_active_member = st.radio("Is active member?", ["Yes", "No"], horizontal=True)

    predict = st.button("Predict churn risk")

# ------------------------------------------------------------------
# Prediction
# ------------------------------------------------------------------
if predict:
    customer_data = pd.DataFrame(
        [
            {
                "CreditScore": credit_score,
                "Gender": 1 if gender == "Male" else 0,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": num_of_products,
                "HasCrCard": 1 if has_cr_card == "Yes" else 0,
                "IsActiveMember": 1 if is_active_member == "Yes" else 0,
                "EstimatedSalary": estimated_salary,
                "Geography_France": 1 if geography == "France" else 0,
                "Geography_Germany": 1 if geography == "Germany" else 0,
                "Geography_Spain": 1 if geography == "Spain" else 0,
            }
        ]
    )[feature_names]

    with st.spinner("Analysing customer..."):
        scaled = scaler.transform(customer_data)
        prob = float(model.predict(scaled, verbose=0)[0][0])

    st.session_state["result"] = {
        "prob": prob,
        "summary": {
            "Geography": geography,
            "Age": age,
            "Tenure": f"{tenure} yrs",
            "Balance": f"{balance:,.0f}",
            "Products": num_of_products,
            "Active member": is_active_member,
        },
    }

with right:
    with st.container(border=True):
        card_header("Prediction result", "Updated each time you run a prediction")
        result = st.session_state.get("result")

        if result is None:
            st.markdown(
                """
<div class="empty-state">
    <div class="big">No prediction yet</div>
    Fill in the customer details and select <b>Predict churn risk</b>.
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            prob = result["prob"]
            high = prob >= threshold

            st.markdown(gauge_svg(prob, threshold), unsafe_allow_html=True)

            if high:
                st.markdown(
                    '<div class="result-banner result-risk"><b>High churn risk</b>'
                    "This customer is likely to leave. Consider a retention offer or a call from their relationship manager.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-banner result-safe"><b>Low churn risk</b>'
                    "This customer is likely to stay. No immediate action needed.</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
<div class="stat-row">
    <div class="stat"><div class="k">Churn probability</div><div class="v">{prob*100:.2f}%</div></div>
    <div class="stat"><div class="k">Retention probability</div><div class="v">{(1-prob)*100:.2f}%</div></div>
</div>
""",
                unsafe_allow_html=True,
            )

            rows = "".join(
                f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in result["summary"].items()
            )
            st.markdown(
                f'<table class="summary-table">{rows}</table>', unsafe_allow_html=True
            )
            st.caption(f"Threshold: {threshold:.0%}. The marker on the gauge shows where it sits.")