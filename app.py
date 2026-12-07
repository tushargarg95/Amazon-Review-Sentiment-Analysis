import joblib
import streamlit as st

vector = joblib.load("vector.pkl")
model = joblib.load("knn_model.pkl")

# Page Configuration
st.set_page_config(
page_title="Amazon Review Sentiment",
page_icon="🛒",
layout="centered"
)

# Title
st.title("🛒 Amazon Fine Food Review Sentiment Analysis")

st.write(
"Enter an Amazon food review below and the model will predict "
"whether the review is Positive or Negative."
)

# Review input
review = st.text_area(
"Enter your review:",
placeholder="Example: The food was amazing and tasted great!",
height=150
)

# Prediction button
if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        # Convert text into TF-IDF
        review_vector = vector.transform([review])

        # Prediction
        prediction = model.predict(review_vector)[0]

        # Display result
        if prediction == 1:
            st.success("😊 Positive Review")

        else:
            st.error("😞 Negative Review") 