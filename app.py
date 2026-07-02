import streamlit as st
import pickle
import numpy as np

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------
st.set_page_config(
    page_title="Sales Revenue Prediction",
    page_icon="💰",
    layout="centered"
)

# ---------------------------------------------------
# Load Model
# ---------------------------------------------------
model = pickle.load(open("model_pickle", "rb"))
poly = pickle.load(open("poly_pickle", "rb"))

# ---------------------------------------------------
# CSS
# ---------------------------------------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fb;
}

h1{
    text-align:center;
}

.stButton>button{
    width:100%;
    background:#0066cc;
    color:white;
    height:50px;
    border-radius:10px;
    font-size:18px;
    font-weight:bold;
    border:none;
}

.stButton>button:hover{
    background:#004d99;
    color:white;
}

.result{
    background:#d4edda;
    color:#155724;
    padding:20px;
    border-radius:10px;
    text-align:center;
    font-size:28px;
    font-weight:bold;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:30px;
    font-size:15px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# Title
# ---------------------------------------------------
st.title("💰 Sales Revenue Prediction")

st.markdown(
    "<p style='text-align:center;color:gray;'>Polynomial Regression Model</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------------------------
# Input Section
# ---------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    units_sold = st.number_input(
        "Units Sold",
        min_value=1,
        value=100
    )

    price_per_unit = st.number_input(
        "Price Per Unit (₹)",
        min_value=1.0,
        value=100.0,
        step=1.0
    )

with col2:

    returned = st.selectbox(
        "Product Returned",
        ["No", "Yes"]
    )

returned = 1 if returned == "Yes" else 0

st.write("")

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------

if st.button("Predict Revenue"):

    features = np.array([[
        units_sold,
        price_per_unit,
        returned
    ]])

    X_poly = poly.transform(features)

    prediction = model.predict(X_poly)

    st.markdown(
        f"""
        <div class='result'>
            Predicted Revenue
            <br><br>
            ₹ {prediction[0]:,.2f}
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    "<div class='footer'>Developed using Streamlit • Scikit-Learn</div>",
    unsafe_allow_html=True
)