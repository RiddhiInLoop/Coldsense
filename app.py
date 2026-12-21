import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(page_title="Produce Demand & Supply", layout="wide")

st.title("🍌 Banana Demand & Supply Forecasting")
st.markdown("### End-to-End Predictive Analytics")

st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard Overview", "Model Performance", "Data Explorer"])

@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/integrated_demand_supply_loss_cleaned.csv")
    df['date'] = pd.to_datetime(df['date'])
    return df[df['product_category'].str.contains('Banana', case=False, na=False)]

df = load_data()

if page == "Dashboard Overview":
    st.header("Real-Time Forecasting Overview")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records (Days)", len(df))
    col2.metric("Avg Daily Demand (kg)", round(df['quantity_sold_kg'].mean(), 2))
    col3.metric("Avg Supply Gap (kg)", round(df['supply_gap_kg'].mean(), 2))
    
    st.subheader("Historical Demand vs Supply Gap")
    fig = px.line(df, x='date', y=['quantity_sold_kg', 'supply_gap_kg'], 
                  labels={'value': 'Kilograms (kg)', 'variable': 'Metric'},
                  title="Demand (Sold) and Supply Shortage over Time")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Freshness & Wastage Impact")
    
    # Fill NaNs with 0 for visualization purposes to prevent Plotly errors
    plot_df = df.copy()
    plot_df['actual_wastage_kg'] = plot_df['actual_wastage_kg'].fillna(0)
    
    fig2 = px.scatter(plot_df, x='near_expiry_quantity_kg', y='supply_gap_kg', 
                      color='actual_wastage_kg', size='actual_wastage_kg',
                      title="How Expiry & Wastage Impact the Supply Gap",
                      labels={'near_expiry_quantity_kg': 'Near Expiry (kg)', 'supply_gap_kg': 'Supply Gap (kg)'})
    st.plotly_chart(fig2, use_container_width=True)

elif page == "Model Performance":
    st.header("Machine Learning Evaluation (Test Set)")
    
    st.subheader("Demand Forecasting Models")
    if os.path.exists('reports/demand_model_comparison.csv'):
        demand_metrics = pd.read_csv('reports/demand_model_comparison.csv')
        st.dataframe(demand_metrics.style.highlight_min(subset=['MAE', 'RMSE', 'WAPE'], color='lightgreen'))
        
        fig_d = px.bar(demand_metrics, x='Model', y='MAE', title='Demand Models: Mean Absolute Error (Lower is Better)')
        st.plotly_chart(fig_d, use_container_width=True)
    else:
        st.info("Demand models haven't been trained yet.")
        
    st.subheader("Supply Gap Models")
    if os.path.exists('reports/supply_model_comparison.csv'):
        supply_metrics = pd.read_csv('reports/supply_model_comparison.csv')
        st.dataframe(supply_metrics.style.highlight_min(subset=['MAE', 'RMSE', 'WAPE'], color='lightgreen'))
        
        fig_s = px.bar(supply_metrics, x='Model', y='MAE', title='Supply Models: Mean Absolute Error (Lower is Better)')
        st.plotly_chart(fig_s, use_container_width=True)
    else:
        st.info("Supply models haven't been trained yet.")

elif page == "Data Explorer":
    st.header("Raw Data Explorer")
    st.write("Browse the underlying ground truth data.")
    st.dataframe(df.tail(100)) # Show last 100 days
    
    st.download_button(
        label="Download Cleaned Dataset as CSV",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name='banana_demand_supply.csv',
        mime='text/csv',
    )
