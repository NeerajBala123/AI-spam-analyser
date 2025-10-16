# spam_classifier.py
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Spam Classifier", page_icon="📧")

st.title("📧 AI Spam Message Classifier")
st.write("Classify messages as **Spam** or **Not Spam** using a simple NLP model.")

# --- Step 1: Dataset ---
data = {
    'message': [
        'Congratulations! You have won a $1000 Walmart gift card. Click here to claim now!',
        'Hey, are we still meeting for lunch today?',
        'Earn money fast! Limited offer just for you!',
        'Can you send me the report by evening?',
        'Win a free trip to Paris now!!!',
        'Let’s catch up this weekend.',
        'Your OTP for login is 458912',
        'Claim your free prize at our website today!',
        'Are you coming to class tomorrow?',
        'URGENT! You have been selected for a cash reward.'
    ],
    'label': [
        'spam', 'ham', 'spam', 'ham', 'spam',
        'ham', 'ham', 'spam', 'ham', 'spam'
    ]
}

df = pd.DataFrame(data)

# --- Step 2: Preprocessing and training ---
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

vectorizer = CountVectorizer()
X_train_cv = vectorizer.fit_transform(X_train)
X_test_cv = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_cv, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test_cv))

st.sidebar.header("📊 Model Info")
st.sidebar.write(f"**Model:** Naive Bayes Classifier")
st.sidebar.write(f"**Accuracy:** {accuracy*100:.2f}%")

# --- Step 3: User input ---
st.subheader("🔍 Try it yourself")
user_input = st.text_area("Enter a message to classify:")

if st.button("Classify"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message.")
    else:
        input_cv = vectorizer.transform([user_input])
        prediction = model.predict(input_cv)[0]

        if prediction == "spam":
            st.error("🚨 This message is **Spam**!")
        else:
            st.success("✅ This message is **Not Spam** (Ham).")

st.markdown("---")
st.caption("Built with ❤️ using Streamlit and scikit-learn.")
