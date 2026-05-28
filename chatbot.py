import nltk
import numpy as np
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()

# ─────────────────────────────────────────────
# KNOWLEDGE BASE — Intents & Responses
# ─────────────────────────────────────────────
intents = {
    "greeting": {
        "patterns": [
            "hello", "hi", "hey", "good morning", "good evening",
            "what's up", "howdy", "hi there", "greetings"
        ],
        "responses": [
            "Hey there! 👋 How can I help you today?",
            "Hello! Great to see you. What's on your mind?",
            "Hi! I'm your AI assistant. Ask me anything!"
        ]
    },
    "farewell": {
        "patterns": [
            "bye", "goodbye", "see you", "see ya", "take care",
            "later", "good night", "farewell", "quit", "exit"
        ],
        "responses": [
            "Goodbye! Have a wonderful day! 🌟",
            "See you later! Take care 👋",
            "Bye! Don't hesitate to come back if you need help!"
        ]
    },
    "thanks": {
        "patterns": [
            "thanks", "thank you", "thank you so much", "appreciate it",
            "that's helpful", "great help", "awesome", "nice"
        ],
        "responses": [
            "You're welcome! 😊",
            "Happy to help! Let me know if you need anything else.",
            "Anytime! That's what I'm here for 🤖"
        ]
    },
    "about": {
        "patterns": [
            "who are you", "what are you", "tell me about yourself",
            "what can you do", "your name", "are you a bot", "are you an ai"
        ],
        "responses": [
            "I'm an AI chatbot built using Python, NLTK, and TF-IDF! I understand your questions using NLP techniques and try to respond helpfully. 🤖",
            "I'm a rule-based chatbot trained on intents. I use TF-IDF vectorization and cosine similarity to understand what you're saying!",
            "Great question! I'm an NLP-powered chatbot. My 'brain' uses text preprocessing, lemmatization, and cosine similarity to match your message to the best response."
        ]
    },
    "help": {
        "patterns": [
            "help", "what should i ask", "what topics", "what do you know",
            "i need help", "can you help", "guide me", "options"
        ],
        "responses": [
            "I can chat about: 👋 Greetings | 🤖 About me | 💬 General conversation | 🧠 AI/ML basics | 🌤️ How I work | Just type naturally!",
            "Feel free to ask me anything! I understand greetings, questions about AI/ML, how chatbots work, and general conversation topics.",
        ]
    },
    "how_it_works": {
        "patterns": [
            "how do you work", "how are you built", "what technology", "how do you understand",
            "explain yourself", "what is tfidf", "what is nlp", "machine learning"
        ],
        "responses": [
            "Here's how I work: 1️⃣ Your input is tokenized and lemmatized using NLTK. 2️⃣ TF-IDF converts text to numerical vectors. 3️⃣ Cosine similarity finds the closest matching intent. 4️⃣ A response is picked from the matched intent. It's NLP in action!",
            "I use TF-IDF (Term Frequency–Inverse Document Frequency) + Cosine Similarity. This lets me measure how 'close' your message is to known patterns, even with slight variations in wording!"
        ]
    },
    "ai_ml": {
        "patterns": [
            "what is ai", "what is machine learning", "what is deep learning",
            "explain neural network", "what is nlp", "artificial intelligence"
        ],
        "responses": [
            "AI (Artificial Intelligence) is the simulation of human intelligence in machines. ML is a subset of AI where machines learn from data. Deep Learning uses neural networks with many layers. NLP helps machines understand human language — like how I work! 🧠",
            "Machine Learning = teaching computers to learn patterns from data without explicit programming. Think spam filters, recommendation systems, and chatbots like me!"
        ]
    },
    "weather": {
        "patterns": [
            "weather", "temperature", "forecast", "is it raining", "hot outside", "cold outside"
        ],
        "responses": [
            "I don't have access to live weather data, but I'd recommend checking weather.com or Google Weather for the latest forecast! ☁️",
            "Weather updates are beyond my current capabilities, but your phone's weather app will have real-time info! 🌦️"
        ]
    },
    "joke": {
        "patterns": [
            "tell me a joke", "joke", "make me laugh", "funny", "humor"
        ],
        "responses": [
            "Why do programmers prefer dark mode? Because light attracts bugs! 🐛😄",
            "A SQL query walks into a bar, walks up to two tables and asks... 'Can I join you?' 😂",
            "Why did the neural network break up with the decision tree? It said 'you're too shallow.' 🤖💔"
        ]
    },
    "default": {
        "patterns": [],
        "responses": [
            "Hmm, I'm not sure I understood that. Could you rephrase? 🤔",
            "That's an interesting one! I'm still learning. Try asking something else.",
            "I didn't quite catch that. Maybe try: 'What can you do?' to see what I know!"
        ]
    }
}


# ─────────────────────────────────────────────
# NLP PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    return " ".join([lemmatizer.lemmatize(t) for t in tokens if t.isalpha()])


def build_corpus():
    corpus = []
    labels = []
    for intent, data in intents.items():
        if intent == "default":
            continue
        for pattern in data["patterns"]:
            corpus.append(preprocess(pattern))
            labels.append(intent)
    return corpus, labels


# ─────────────────────────────────────────────
# CHATBOT RESPONSE ENGINE
# ─────────────────────────────────────────────
corpus, labels = build_corpus()
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)


def get_response(user_input: str) -> str:
    processed = preprocess(user_input)
    user_vec = vectorizer.transform([processed])
    similarities = cosine_similarity(user_vec, tfidf_matrix)[0]
    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]

    THRESHOLD = 0.15  # Minimum confidence to match an intent

    if best_score < THRESHOLD:
        intent = "default"
    else:
        intent = labels[best_idx]

    responses = intents[intent]["responses"]
    return np.random.choice(responses)


# ─────────────────────────────────────────────
# CLI MODE (optional test)
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🤖 AI Chatbot (CLI Mode) — type 'quit' to exit\n")
    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["quit", "exit"]:
            print("Bot: Goodbye! 👋")
            break
        response = get_response(user_input)
        print(f"Bot: {response}\n")