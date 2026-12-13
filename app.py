
from pathlib import Path

import joblib
import streamlit as st

from src.preprocessing import clean_text

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_DIR / "models" / "full" / "final_sentiment_model.joblib"
)


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    vectorizer = bundle["tfidf_vectorizer"]
    return model, vectorizer


st.set_page_config(
    page_title="IMDB Sentiment Classifier",
    page_icon="🎬"
)

st.title("🎬 Movie Review Sentiment Classifier")
st.write(
    "Enter a movie review to predict whether its sentiment "
    "is positive or negative."
)

review = st.text_area(
    "Enter your movie review:",
    height=180,
    placeholder="Type your review here..."
)

if st.button("Predict Sentiment"):
    if not review.strip():
        st.warning("Please enter a movie review first.")

    else:
        try:
            model, vectorizer = load_model()

            cleaned_review = clean_text(review)
            review_vector = vectorizer.transform([cleaned_review])

            prediction = model.predict(review_vector)[0]

            probabilities = model.predict_proba(review_vector)[0]
            confidence = max(probabilities) * 100

            if int(prediction) == 1:
                st.success("Predicted Sentiment: POSITIVE")
            elif int(prediction) == 0:
                st.error("Predicted Sentiment: NEGATIVE")
            else:
                st.info(f"Predicted Sentiment: {prediction}")

            st.write(f"Prediction confidence: {confidence:.2f}%")

        except FileNotFoundError:
            st.error("Model file not found. Check the model path.")

        except Exception as error:
            st.error(f"Prediction failed: {error}")
