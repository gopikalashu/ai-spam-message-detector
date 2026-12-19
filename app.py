
import streamlit as st
import joblib
import re

# Load saved model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Website title
st.title("📩 AI Spam Message Detector")

st.write("Enter a message below to check whether it is Spam or Not Spam.")

# User input
message = st.text_area("Enter your message:")

# Prediction button
if st.button("Check Message"):

    if message.strip():

        cleaned_message = clean_text(message)

        message_vector = vectorizer.transform([cleaned_message])

        prediction = model.predict(message_vector)

        if prediction[0] == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

    else:
        st.warning("Please enter a message first.")
