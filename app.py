import streamlit as st
import pandas as pd
import os

st.set_page_config(layout="wide")
st.title("🚗 Vehicle Detection Dashboard")

log_path = "output_files/in_out_log.csv"

if os.path.exists(log_path):
    df = pd.read_csv(log_path)
    st.subheader("📊 Detection Summary")
    st.write(df)

    if 'VehicleTypes' in df.columns:
        st.subheader("🚙 Vehicle Type Counts")
        import ast
        vehicle_dict = ast.literal_eval(df['VehicleTypes'].iloc[0])
        st.bar_chart(pd.Series(vehicle_dict))
else:
    st.warning("Log file not found.")
