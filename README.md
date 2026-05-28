# 🤖 AI Chatbot

A rule-based AI Chatbot built using Python, NLTK, TF-IDF, and Streamlit.

## How it works
- User input is tokenized and lemmatized using NLTK
- TF-IDF converts text to numerical vectors
- Cosine Similarity finds the closest matching intent
- A response is picked from the matched intent

## Tech Stack
- Python
- NLTK
- scikit-learn (TF-IDF + Cosine Similarity)
- Streamlit

## Run Locally
pip install streamlit nltk scikit-learn numpy
streamlit run app.py

## Intents Supported
Greetings, Farewell, Thanks, About, Help, How it works, AI/ML, Weather, Jokes
