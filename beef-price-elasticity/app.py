import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# Page Config
st.set_page_config(page_title="Beef Price Elasticity Simulator", page_icon="🥩")

st.title("🥩 Beef Price Elasticity & Revenue Simulator")
st.write("An interactive machine learning app to analyze consumer demand for beef and calculate revenue impact.")

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv("beef.csv")
    df['log_price'] = np.log(df['Price'])
    df['log_quantity'] = np.log(df['Quantity'])
    return df

df = load_data()

# Train Regression Model
X = df[['log_price']]
y = df['log_quantity']
model = LinearRegression()
model.fit(X, y)

elasticity = model.coef_[0]

# Display Elasticity Metric
st.subheader("1. Price Elasticity of Demand")
st.metric(label="Elasticity Score", value=f"{elasticity:.2f}")

if abs(elasticity) < 1:
    st.info("💡 **Demand is Inelastic:** Consumers are not very sensitive to small price changes. Raising prices moderately increases revenue.")
else:
    st.warning("⚠️ **Demand is Elastic:** Consumers are sensitive to price changes. Raising prices significantly reduces demand.")

# Interactive Price Simulator
st.subheader("2. Price & Revenue Simulator")
price_input = st.slider("Select Price per Unit ($)", min_value=100.0, max_value=350.0, value=230.0, step=5.0)

# Predict Demand & Revenue
log_price_input = np.log([[price_input]])
pred_log_qty = model.predict(log_price_input)[0]
pred_qty = np.exp(pred_log_qty)
expected_revenue = price_input * pred_qty

col1, col2 = st.columns(2)
col1.metric("Predicted Quantity Demanded", f"{pred_qty:.2f} units")
col2.metric("Expected Revenue", f"${expected_revenue:,.2f}")

# Historical Data Table
st.subheader("3. Historical Data (1977 - 1999)")
st.dataframe(df[['Year', 'Quarter', 'Price', 'Quantity']])