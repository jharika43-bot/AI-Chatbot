import streamlit as st
from chatbot import get_response

st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
.stApp { background: #0d0f14; color: #e8eaf0; }
#MainMenu, footer, header {visibility: hidden;}
.chat-header { text-align: center; padding: 2rem 0 1rem; }
.chat-header h1 { font-size: 2.2rem; font-weight: 700; background: linear-gradient(135deg, #00d4ff, #7b61ff); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0; }
.chat-header p { color: #666a7a; font-size: 0.9rem; margin-top: 0.4rem; font-family: 'JetBrains Mono', monospace; }
.msg-container { display: flex; margin: 0.6rem 0; align-items: flex-end; gap: 0.6rem; }
.msg-container.user { flex-direction: row-reverse; }
.avatar { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; flex-shrink: 0; }
.avatar.bot { background: linear-gradient(135deg, #00d4ff22, #7b61ff33); border: 1px solid #7b61ff44; }
.avatar.user { background: linear-gradient(135deg, #ff6b6b22, #ff9f4333); border: 1px solid #ff6b6b44; }
.bubble { max-width: 72%; padding: 0.75rem 1.1rem; border-radius: 18px; font-size: 0.95rem; line-height: 1.5; }
.bubble.bot { background: #1a1d28; border: 1px solid #2a2d3e; border-bottom-left-radius: 4px; color: #d4d8eb; }
.bubble.user { background: linear-gradient(135deg, #7b61ff, #00d4ff); border-bottom-right-radius: 4px; color: white; }
.chat-divider { border: none; border-top: 1px solid #1e2130; margin: 1rem 0; }
.stTextInput > div > div > input { background: #1a1d28 !important; border: 1px solid #2a2d3e !important; color: #e8eaf0 !important; border-radius: 12px !important; padding: 0.75rem 1rem !important; }
.stTextInput > div > div > input:focus { border-color: #7b61ff !important; box-shadow: 0 0 0 2px #7b61ff22 !important; }
.stButton > button { background: linear-gradient(135deg, #7b61ff, #00d4ff) !important; color: white !important; border: none !important; border-radius: 12px !important; font-weight: 600 !important; width: 100%; }
.stats-bar { display: flex; gap: 1rem; justify-content: center; margin: 0.5rem 0 1.5rem; flex-wrap: wrap; }
.stat-chip { background: #131620; border: 1px solid #1e2130; padding: 0.25rem 0.8rem; border-radius: 20px; font-size: 0.78rem; color: #555b75; font-family: 'JetBrains Mono', monospace; }
.stat-chip span { color: #7b61ff; }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown("""
<div class="chat-header">
    <h1>🤖 AI Chatbot</h1>
    <p>NLP-powered · TF-IDF · Cosine Similarity · NLTK</p>
</div>
""", unsafe_allow_html=True)

total_msgs = len(st.session_state.messages)
st.markdown(f"""
<div class="stats-bar">
    <div class="stat-chip">messages: <span>{total_msgs}</span></div>
    <div class="stat-chip">model: <span>TF-IDF + Cosine</span></div>
    <div class="stat-chip">intents: <span>10</span></div>
</div>
""", unsafe_allow_html=True)

chat_placeholder = st.empty()

def render_chat():
    with chat_placeholder.container():
        if not st.session_state.messages:
            st.markdown("""
            <div class="msg-container">
                <div class="avatar bot">🤖</div>
                <div class="bubble bot">
                    Hey! I'm your AI assistant 👋 Ask me anything — try <strong>"How do you work?"</strong> or <strong>"Tell me a joke"</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                role_class = "user" if msg["role"] == "user" else "bot"
                avatar = "👤" if msg["role"] == "user" else "🤖"
                st.markdown(f"""
                <div class="msg-container {role_class}">
                    <div class="avatar {role_class}">{avatar}</div>
                    <div class="bubble {role_class}">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

render_chat()

st.markdown('<hr class="chat-divider">', unsafe_allow_html=True)

suggestions = ["👋 Hello!", "🤖 What are you?", "😂 Tell me a joke", "🧠 How do you work?", "🆘 Help"]
cols = st.columns(len(suggestions))
for i, (col, chip) in enumerate(zip(cols, suggestions)):
    with col:
        if st.button(chip, key=f"chip_{i}"):
            user_text = chip.split(" ", 1)[1]
            st.session_state.messages.append({"role": "user", "content": chip})
            response = get_response(user_text)
            st.session_state.messages.append({"role": "bot", "content": response})
            st.rerun()

col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input(
        label="Your message",
        placeholder="Type a message...",
        key="user_input",
        label_visibility="collapsed"
    )
with col2:
    send = st.button("Send")

if send and user_input.strip():
    msg = user_input.strip()
    st.session_state.messages.append({"role": "user", "content": msg})
    response = get_response(msg)
    st.session_state.messages.append({"role": "bot", "content": response})
    st.rerun()

if st.session_state.messages:
    if st.button("Clear Chat", key="clear"):
        st.session_state.messages = []
        st.rerun()
