import streamlit as st
import pandas as pd
import pickle

def load_model_cached(path: str):
    """Load a scikit-learn model from pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)

def display_metrics(metrics: dict):
    """Display metrics in Streamlit columns."""
    cols = st.columns(len(metrics))
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.4f}")
