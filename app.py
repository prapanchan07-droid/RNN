import os
import json
import streamlit as st
from pathlib import Path

from src.inference import Seq2SeqTranslator, clean_sentence


# -------------------------------------------------------------------
# STREAMLIT APP CONFIGURATION & CACHING
# -------------------------------------------------------------------
st.set_page_config(
    page_title="English → French NMT",
    page_icon="🔠",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource(show_spinner="Loading NMT Model & Vocabulary Artifacts...")
def load_nmt_translator():
    """
    Cached loader function ensuring the Seq2Seq LSTM model and tokenizers
    are loaded once into memory without retraining.
    """
    translator = Seq2SeqTranslator(models_dir="models", artifacts_dir="artifacts")
    return translator


@st.cache_data
def load_eval_metrics():
    """
    Cached loader for BLEU evaluation scores and config metadata.
    """
    artifacts_path = Path("artifacts")
    bleu_file = artifacts_path / "bleu_scores.json"
    config_file = artifacts_path / "config.json"
    
    bleu_scores = {}
    config_data = {}
    
    if bleu_file.exists():
        with open(bleu_file, "r", encoding="utf-8") as f:
            bleu_scores = json.load(f)
            
    if config_file.exists():
        with open(config_file, "r", encoding="utf-8") as f:
            config_data = json.load(f)
            
    return bleu_scores, config_data


# Load model & artifacts
try:
    translator = load_nmt_translator()
    bleu_scores, config_data = load_eval_metrics()
    model_loaded = True
except Exception as e:
    translator = None
    bleu_scores, config_data = {}, {}
    model_loaded = False
    load_error_msg = str(e)


# -------------------------------------------------------------------
# SIDEBAR CONTENT
# -------------------------------------------------------------------
st.sidebar.title("🤖 Model Details")
st.sidebar.markdown("**Architecture:** Encoder-Decoder LSTM")
st.sidebar.markdown("**Framework:** TensorFlow / Keras")
st.sidebar.markdown("**Task:** English → French Seq2Seq Translation")
st.sidebar.markdown("---")

if config_data:
    st.sidebar.subheader("📊 Dataset & Vocab Stats")
    st.sidebar.write(f"- **English Vocab:** {config_data.get('vocab_size_en', 'N/A'):,}")
    st.sidebar.write(f"- **French Vocab:** {config_data.get('vocab_size_fr', 'N/A'):,}")
    st.sidebar.write(f"- **Max English Len:** {config_data.get('max_len_en', 'N/A')} words")
    st.sidebar.write(f"- **Max French Len:** {config_data.get('max_len_fr', 'N/A')} words")

if bleu_scores:
    st.sidebar.markdown("---")
    st.sidebar.subheader("🏆 Test Set BLEU Scores")
    st.sidebar.metric("BLEU-1 (Unigram)", f"{bleu_scores.get('bleu_1', 0.0)}%")
    st.sidebar.metric("BLEU-4 (Cumulative)", f"{bleu_scores.get('bleu_4', 0.0)}%")

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Note:** This system operates autoregressively using a trained LSTM Seq2Seq model with teacher forcing."
)


# -------------------------------------------------------------------
# MAIN APPLICATION INTERFACE
# -------------------------------------------------------------------
st.title("English → French Neural Machine Translation")
st.subheader("Powered by LSTM Seq2Seq Architecture")

st.markdown("""
Enter an English sentence below or click one of the quick sample buttons to test the LSTM Sequence-to-Sequence translation pipeline.
""")

if not model_loaded:
    st.error(f"⚠️ Model artifacts not found or failed to load. Error: {load_error_msg}")
    st.info("Please run `python src/train.py` first to train and export the model artifacts to `models/` and `artifacts/`.")
    st.stop()

# Preset Sample Sentences
st.markdown("### 💡 Quick Try Preset Examples:")
col1, col2, col3, col4, col5 = st.columns(5)

default_text = "How are you?"

if col1.button("How are you?"):
    default_text = "How are you?"
if col2.button("I love this book."):
    default_text = "I love this book."
if col3.button("Where are you going?"):
    default_text = "Where are you going?"
if col4.button("Good morning."):
    default_text = "Good morning."
if col5.button("What is your name?"):
    default_text = "What is your name?"

# Text Input Box
user_input = st.text_input(
    label="Input English Sentence:",
    value=default_text,
    placeholder="e.g. Where are you going?"
)

translate_clicked = st.button("Translate 🚀", type="primary")

if user_input or translate_clicked:
    if user_input.strip():
        with st.spinner("Translating sentence..."):
            french_translation = translator.translate(user_input)
            
        st.markdown("---")
        st.markdown("### 🇫🇷 French Translation:")
        st.success(f"**{french_translation}**")
        
        # Details Expander
        with st.expander("🔍 Inspection & Processing Pipeline"):
            st.write(f"- **Raw Input English:** `{user_input}`")
            st.write(f"- **Cleaned Input:** `{clean_sentence(user_input)}`")
            st.write(f"- **Decoded Output:** `{french_translation}`")
    else:
        st.warning("Please enter a valid English sentence to translate.")

# Architecture Explanatory Section
st.markdown("---")
st.markdown("### 🏗️ Seq2Seq LSTM Architecture")
st.markdown("""
```
ENGLISH SENTENCE  -->  Embedding Layer  -->  Encoder LSTM  -->  Context Vector (Hidden + Cell State)
                                                                       |
FRENCH TRANSLATION <--  Softmax Dense   <--  Decoder LSTM  <------------------
```
1. **Encoder LSTM**: Reads the English input sequence word by word and compresses its meaning into internal hidden ($h$) and cell ($c$) state vectors.
2. **Decoder LSTM**: Initialized with the encoder's final states, it predicts French tokens autoregressively one by one starting from the `<start>` token until the `<end>` token is produced.
""")
