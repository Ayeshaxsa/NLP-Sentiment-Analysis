import streamlit as st
import joblib
import nltk
import string

nltk.download('stopwords')
from nltk.corpus import stopwords

# Load model and vectorizer
vectorizer = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("emotion_model.pkl")

stop_words = set(stopwords.words('english'))

def clean_text(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans('', '', string.punctuation))
    txt = ''.join(c for c in txt if not c.isdigit())
    txt = ''.join(c for c in txt if c.isascii())
    words = txt.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

emotion_map = {
    0: "Sadness",
    1: "Anger",
    2: "Love",
    3: "Fear",
    4: "Surprise",
    5: "Joy"
}

st.title("Emotion Detection App 💬")

text = st.text_area("Enter text")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter text")
    else:
        cleaned = clean_text(text)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        st.success(f"Predicted Emotion: {emotion_map[prediction]}")
