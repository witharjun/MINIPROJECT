import os
import re
import json
import pickle

import numpy as np
import streamlit as st
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ----------------------------------------------------------------------
# Page config & styling
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="AI News Headline Generator",
    page_icon="📰",
    layout="centered",
)

st.markdown("""
<style>
    .main-title { font-size: 1.9rem; font-weight: 800; margin-bottom: 0; }
    .subtitle { color: #6b7280; font-size: 0.95rem; margin-top: 0.2rem; margin-bottom: 1.2rem; }
    .footer-note { color: #9ca3af; font-size: 0.8rem; margin-top: 2rem; text-align: center; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">📰 AI News Headline Generator</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Type a news description below and get an AI-generated headline — chat-style.</p>',
    unsafe_allow_html=True
)

# ----------------------------------------------------------------------
# Load model artifacts (cached so it only loads once)
# ----------------------------------------------------------------------
ARTIFACTS_DIR = "model_artifacts"

@st.cache_resource
def load_artifacts():
    encoder_model = load_model(os.path.join(ARTIFACTS_DIR, "encoder_model.keras"), compile=False)
    decoder_model = load_model(os.path.join(ARTIFACTS_DIR, "decoder_model.keras"), compile=False)

    with open(os.path.join(ARTIFACTS_DIR, "art_tokenizer.pkl"), "rb") as f:
        art_tokenizer = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "head_tokenizer.pkl"), "rb") as f:
        head_tokenizer = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "config.json"), "r") as f:
        config = json.load(f)

    return encoder_model, decoder_model, art_tokenizer, head_tokenizer, config


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_headline(article_text, encoder_model, decoder_model, art_tokenizer, head_tokenizer, config):
    max_article_len = config["MAX_ARTICLE_LEN"]
    max_headline_len = config["MAX_HEADLINE_LEN"]

    head_word_index = head_tokenizer.word_index
    head_index_word = head_tokenizer.index_word

    cleaned = clean_text(article_text)
    seq = art_tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_article_len, padding="post")

    enc_outs, h, c = encoder_model.predict(padded, verbose=0)

    if "sostok" not in head_word_index:
        return "(Model vocabulary missing start token -- check training data preprocessing.)"

    target_seq = np.array([[head_word_index["sostok"]]])
    stop = False
    generated = []

    while not stop:
        output_tokens, h, c = decoder_model.predict([target_seq, enc_outs, h, c], verbose=0)
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = head_index_word.get(sampled_token_index, "")

        if sampled_word == "eostok" or len(generated) >= max_headline_len - 1:
            stop = True
        elif sampled_word:
            generated.append(sampled_word)

        target_seq = np.array([[sampled_token_index]])

    return " ".join(generated) if generated else "I couldn't generate a headline for that -- try rephrasing or adding more detail."


# ----------------------------------------------------------------------
# Chat state
# ----------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! Send me a news description and I'll generate a headline for it."
        }
    ]

artifacts_missing = not os.path.exists(ARTIFACTS_DIR)

if artifacts_missing:
    st.error(
        "Model artifacts not found. Run the notebook's 'Save the Model for the Web App' "
        "step, then place the generated `model_artifacts/` folder next to this app.py file."
    )
else:
    encoder_model, decoder_model, art_tokenizer, head_tokenizer, config = load_artifacts()

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input at the bottom, like ChatGPT
    user_input = st.chat_input("Type a news description...")

    if user_input:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate and show assistant reply
        with st.chat_message("assistant"):
            with st.spinner("Generating headline..."):
                headline = generate_headline(
                    user_input, encoder_model, decoder_model,
                    art_tokenizer, head_tokenizer, config
                )
            reply = f"**{headline}**"
            st.markdown(reply)

        st.session_state.messages.append({"role": "assistant", "content": reply})

    if len(st.session_state.messages) > 1:
        if st.button("Clear conversation"):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Hi! Send me a news description and I'll generate a headline for it."
                }
            ]
            st.rerun()

st.markdown(
    '<p class="footer-note">Deep Learning &amp; NLP Mini Project — Headline Generation with LSTM + Attention</p>',
    unsafe_allow_html=True
)
