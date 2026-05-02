import streamlit as st
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils import load_model

# Load model
model = load_model()

st.set_page_config(page_title="House Price Predictor", layout="centered")

# Dark style
st.markdown("""
    <style>
    body {
        background-color: #0E1117;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🏠 House Price Prediction")

area = st.number_input("Area (sq ft)", 500, 5000, 2000)
bedrooms = st.slider("Bedrooms", 1, 5, 3)
bathrooms = st.slider("Bathrooms", 1, 4, 2)
age = st.slider("Age of Property", 0, 30, 10)
parking = st.selectbox("Parking", [0, 1])

if st.button("Predict Price"):
    data = np.array([[area, bedrooms, bathrooms, age, parking]])
    price = model.predict(data)[0]

    st.success(f"Estimated Price: ₹ {int(price):,}")