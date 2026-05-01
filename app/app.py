import streamlit as st
import pandas as pd
import sys
import os

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.predict import predict_sentiment

# Page config
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# Input box
user_input = st.text_area("💬 Enter a comment")

if st.button("🔍 Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        result = predict_sentiment(user_input)

        if result == "positive":
            st.success(f"😊 Sentiment: {result}")
        elif result == "negative":
            st.error(f"😡 Sentiment: {result}")
        else:
            st.info(f"😐 Sentiment: {result}")

# Load dataset
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sentiment_data.csv")
df = pd.read_csv(DATA_PATH)

# Display dataset
st.subheader("📁 Dataset Preview")
st.dataframe(df.head())

# Chart
st.subheader("📊 Sentiment Distribution")
st.bar_chart(df['sentiment'].value_counts())

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Machine Learning & Streamlit")