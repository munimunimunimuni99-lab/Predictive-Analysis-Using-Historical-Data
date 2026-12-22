import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Predictive Analytics Using Historical Data")
st.write("Analyze historical sales data and forecast future sales trends.")

# Upload dataset
st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("historical_data.csv")

# Data cleaning
st.header("2. Historical Data")

if "Date" not in df.columns or "Sales" not in df.columns:
    st.error("CSV must contain Date and Sales columns.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")

df = df.dropna(subset=["Date", "Sales"])
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 4:
    st.error("At least 4 valid records are required.")
    st.stop()

st.dataframe(df, use_container_width=True)

# Key performance indicators
st.header("3. Sales Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Sales", f"₹{df['Sales'].sum():,.2f}")
col2.metric("Average Sales", f"₹{df['Sales'].mean():,.2f}")
col3.metric("Total Records", len(df))

# Historical sales trend
st.header("4. Historical Sales Trend")

fig, ax = plt.subplots()
ax.plot(df["Date"], df["Sales"], marker="o")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Historical Sales Trend")
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Linear regression model
st.header("5. Model Performance")

df["Time"] = np.arange(len(df))

split_index = int(len(df) * 0.8)
split_index = max(2, min(split_index, len(df) - 1))

train = df.iloc[:split_index]
test = df.iloc[split_index:]

x_train = train["Time"].values
y_train = train["Sales"].values

x_test = test["Time"].values
y_test = test["Sales"].values

# Train the model
slope, intercept = np.polyfit(x_train, y_train, 1)

y_pred = slope * x_test + intercept

# Calculate errors
mae = np.mean(np.abs(y_test - y_pred))
rmse = np.sqrt(np.mean((y_test - y_pred) ** 2))

col1, col2 = st.columns(2)

col1.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
col2.metric("Root Mean Squared Error (RMSE)", f"{rmse:.2f}")

if len(y_test) >= 2 and np.sum((y_test - np.mean(y_test)) ** 2) > 0:
    r2 = 1 - (
        np.sum((y_test - y_pred) ** 2) /
        np.sum((y_test - np.mean(y_test)) ** 2)
    )
    st.metric("R² Score", f"{r2:.2f}")
else:
    st.info("R² Score requires at least two test records with varying sales.")

# Actual vs predicted sales
st.header("6. Actual vs Predicted Sales")

comparison = pd.DataFrame({
    "Date": test["Date"].values,
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

st.dataframe(comparison, use_container_width=True)

fig, ax = plt.subplots()
ax.plot(test["Date"], y_test, marker="o", label="Actual Sales")
ax.plot(test["Date"], y_pred, marker="x", label="Predicted Sales")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Actual vs Predicted Sales")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Future sales forecast
st.header("7. Future Sales Forecast")

months = st.slider(
    "Select number of future months",
    min_value=1,
    max_value=12,
    value=6
)

future_time = np.arange(len(df), len(df) + months)

future_sales = slope * future_time + intercept

future_dates = [
    df["Date"].iloc[-1] + pd.DateOffset(months=i)
    for i in range(1, months + 1)
]

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_sales
})

st.subheader("Forecast Results")
st.dataframe(forecast_df, use_container_width=True)

# Forecast chart
fig, ax = plt.subplots()
ax.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)
ax.plot(
    future_dates,
    future_sales,
    marker="x",
    linestyle="--",
    label="Forecast Sales"
)

ax.set_xlabel("Date")
ax.set_ylabel("Sales")
ax.set_title("Future Sales Forecast")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# Download forecast
csv = forecast_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name="sales_forecast.csv",
    mime="text/csv"
)

st.success("Predictive Analytics Dashboard completed successfully!")