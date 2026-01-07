import streamlit as st
import pandas as pd
import pickle
import base64

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="House Rent Prediction",
    page_icon="🏠",
    layout="wide"
)

# -------------------------------------------------
# Background Image & Styling
# -------------------------------------------------
def set_background(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}

        .block-container {{
            padding: 3rem 6rem;
        }}

        h1 {{
            color: #020617 !important;
            font-weight: 900;
        }}

        h2, h3 {{
            color: #020617 !important;
            font-weight: 700;
        }}

        p, label, span {{
            color: #020617 !important;
            font-size: 16px;
            font-weight: 600;
        }}

        input {{
            background-color: #FFFFFF !important;
            color: #020617 !important;
            border-radius: 10px !important;
            border: 2px solid #94A3B8 !important;
            font-weight: 600;
        }}

        div.stButton > button {{
            width: 100%;
            background-color: #1E40AF;
            color: #FFFFFF;
            font-size: 18px;
            font-weight: 800;
            padding: 14px;
            border-radius: 12px;
            border: none;
        }}

        div.stButton > button:hover {{
            background-color: #1E3A8A;
            transform: scale(1.02);
        }}

        .result-box {{
            background-color: #ECFDF5;
            border-left: 6px solid #16A34A;
            padding: 25px;
            border-radius: 12px;
            font-size: 26px;
            font-weight: 900;
            color: #065F46;
            margin-top: 25px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("background.png")

# -------------------------------------------------
# Load Model & Scaler
# -------------------------------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("house_rent_model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

model, scaler = load_model()

# -------------------------------------------------
# Title Section
# -------------------------------------------------
st.markdown(
    """
    <h1 style="text-align:center;">🏠 House Rent Prediction</h1>
    <p style="text-align:center;">
        Machine Learning Based Monthly Rent Estimation System
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# Input Section
# -------------------------------------------------
st.subheader("📌 Property Details")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("Area (sq.ft)", min_value=200, max_value=10000, value=1200)

with col2:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)

with col3:
    washrooms = st.number_input("Washrooms", min_value=1, max_value=10, value=2)

# -------------------------------------------------
# Prediction
# -------------------------------------------------
if st.button("Predict Rent"):
    input_df = pd.DataFrame({
        "Area": [area],
        "Bedrooms": [bedrooms],
        "Washrooms": [washrooms]
    })

    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=scaler.feature_names_in_, fill_value=0)

    prediction = model.predict(scaler.transform(input_df))[0]

    st.markdown(
        f"""
        <div class="result-box">
            Estimated Monthly Rent <br>
            ₹ {int(prediction):,}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.success("Prediction completed successfully")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown(
    """
    <br>
    <p style="text-align:center; color:#020617;">
        Built with ❤️ using Machine Learning & Streamlit
    </p>
    """,
    unsafe_allow_html=True
)