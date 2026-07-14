import streamlit as st
import pickle
import re
import string


# Load Model and Vectorizer

model = pickle.load(open("best_fake_news_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))


# Text Cleaning Function

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


# Page Configuration

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")

st.write(
    "Enter a news article below and click **Predict** to check whether it is Fake or Real."
)

news = st.text_area(
    "Paste News Content",
    height=250,
    placeholder="Enter news article here..."
)

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:

        cleaned = clean_text(news)

        vector = tfidf.transform([cleaned])

        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("✅ This appears to be REAL News.")
        else:
            st.error("❌ This appears to be FAKE News.")