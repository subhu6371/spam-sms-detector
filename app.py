import streamlit as st
import joblib
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
# --- This is the new function ---
def set_bg_from_url(url):
    st.markdown(
         f"""
         <style>
         [data-testid="stAppViewContainer"] {{
             background-image: url("{url}");
             background-attachment: fixed;
             background-size: cover
         }}
         </style>
         """,
         unsafe_allow_html=True
     )
# ---------------------------------

# --- Call the function at the top of your app ---
image_url = "https://plus.unsplash.com/premium_photo-1708939061936-9e4353f9a779?ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D&auto=format&fit=crop&q=80&w=1170"
set_bg_from_url(image_url)

# --- Preprocessing Function (copy-paste from your notebook) ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    tokens = nltk.word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(cleaned_tokens)

# --- Load Model and Vectorizer ---
try:
    model = joblib.load('spam_model.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
except FileNotFoundError:
    st.error("Model files not found. Please train the model first.")
    # Handle error or exit

# --- Streamlit App ---
st.title("Spam Message Detector 📨")
st.write("Enter a message to check if it's spam or ham.")

message = st.text_area("Your Message:")

if st.button("Check Message"):
    if message:
        # 1. Preprocess the user's message
        cleaned_message = preprocess_text(message)

        # 2. Vectorize the message
        vectorized_message = tfidf.transform([cleaned_message])

        # 3. Make prediction
        prediction = model.predict(vectorized_message)[0]

        # 4. Display result
        if prediction == 1:
            st.error("🚨 This looks like SPAM.")
        else:
            st.success("✅ This looks like HAM (not spam).")
    else:
        st.warning("Please enter a message.")