import streamlit as st
import sys
import os

# Add root to path to import src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from src.predict import predict_bias

# --- UI Configuration ---
st.set_page_config(
    page_title="Media Bias Detection",
    page_icon="📰",
    layout="centered"
)

# --- Custom CSS for styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stTextArea textarea {
        background-color: white;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        text-align: