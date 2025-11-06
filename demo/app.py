import json
from pathlib import Path

import pandas as pd
import streamlit as st

from chronos.data.loaders import load_events


st.set_page_config(page_title="CHRONOS Demo", layout="wide")

st.title("CHRONOS Retention Policy Playground")

data_path = st.sidebar.text_input("Dataset", "data/logs.parquet")
budget = st.sidebar.slider("Monthly Budget", min_value=1000, max_value=20000, value=10000, step=500)
st.sidebar.metric("Policy Budget", budget)

if Path(data_path).exists():
    df = load_events(data_path)
    st.metric("Employees", len(df["employee_id"].unique()))
    st.metric("Months", int(df["month"].max() + 1))
    st.subheader("Action Distribution")
    st.bar_chart(df["action"].value_counts())
    st.subheader("Average Reward by Budget")
    grouped = df.groupby("action")["reward"].mean()
    st.bar_chart(grouped)

    st.subheader("Raw Preview")
    st.dataframe(df.head(50))

    config_path = Path(data_path).with_name("config.json")
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fp:
            config = json.load(fp)
        st.sidebar.json(config)
else:
    st.warning("Dataset not found. Run the simulator to generate logs.")

