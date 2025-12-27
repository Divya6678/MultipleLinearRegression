import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Multiple Linear Regression",
    layout="centered"
)

# ---------------- LOAD CSS ----------------
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# ---------------- HEADER ----------------
st.markdown("""
<div class="card">
    <h1>Multiple Linear Regression</h1>
    <p>Predict <b>Tip Amount</b> using multiple features</p>
</div>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return sns.load_dataset("tips")

df = load_data()

# ---------------- DATASET PREVIEW ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- DATA PREPARATION ----------------
X = df[["total_bill", "size"]]
y = df["tip"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- MODEL TRAINING ----------------
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- METRICS ----------------
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X.shape[1] - 1)

# ---------------- VISUALIZATION ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Actual vs Predicted Tip")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.7)
ax.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)
ax.set_xlabel("Actual Tip")
ax.set_ylabel("Predicted Tip")

st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PERFORMANCE ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")

c3, c4 = st.columns(2)
c3.metric("R²", f"{r2:.3f}")
c4.metric("Adj R²", f"{adj_r2:.3f}")

st.markdown('</div>', unsafe_allow_html=True)

# ---------------- COEFFICIENTS ----------------
st.markdown(f"""
<div class="card">
    <h3>Model Coefficients</h3>
    <p>
        <b>Total Bill:</b> {model.coef_[0]:.3f}<br>
        <b>Party Size:</b> {model.coef_[1]:.3f}<br>
        <b>Intercept:</b> {model.intercept_:.3f}
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Tip Amount")

c1, c2 = st.columns(2)

with c1:
    total_bill = st.number_input(
        "Total Bill ($)",
        min_value=float(df["total_bill"].min()),
        max_value=float(df["total_bill"].max()),
        value=30.0,
        step=0.5
    )

with c2:
    size = st.number_input(
        "Party Size",
        min_value=int(df["size"].min()),
        max_value=int(df["size"].max()),
        value=2,
        step=1
    )

input_data = scaler.transform([[total_bill, size]])
predicted_tip = model.predict(input_data)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Tip: ${predicted_tip:.2f}</div>',
    unsafe_allow_html=True
)

st.markdown('</div>', unsafe_allow_html=True)
