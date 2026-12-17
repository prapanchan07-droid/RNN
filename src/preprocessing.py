import os
import re
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def clean_sentence(text, is_french=False):
    """
    Clean and normalize text sentences.
    Preserves English characters, French diacritics (é, è, ê, à, ç, ù, ô, î, ë, ï, ü, œ, æ),
    numbers, and standard punctuation.
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""
    
    text = text.strip().lower()
    
    # Separate punctuation from words with spaces
    text = re.sub(r"([?.!,;:\'\"])", r" \1 ", text)
    
    # Retain standard letters, numbers, punctuation, spaces, and French accents
    if is_french:
        # Keep French accents
        text = re.sub(r"[^a-zA-Z0-9àâäéèêëîïôöùûüçœæ?.!,;:\'\"]+", " ", text)
    else:
        text = re.sub(r"[^a-zA-Z0-9?.!,;:\'\"]+", " ", text)
        
    # Collapse multiple whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_preprocess_dataset(
    csv_path,
    max_samples=100000,
    max_len_en=15,
    max_len_fr=15,
    encoding="latin-1"
):
    """
    Load en-fr dataset from CSV, clean sentences, add special tags,
    and filter by sentence length.
    """
    print(f"Loading dataset from: {csv_path}")
    if max_samples is not None:
        df = pd.read_csv(csv_path, nrows=max_samples, encoding=encoding)
    else:
        df = pd.read_csv(csv_path, encoding=encoding)
        
    print(f"Initial raw rows loaded: {len(df):,}")
    
    # 1. Drop missing values
    df = df.dropna(subset=["en", "fr"]).copy()
    print(f"Rows after dropping missing values: {len(df):,}")
    
    # 2. Drop duplicate pairs
    df = df.drop_duplicates(subset=["en", "fr"]).copy()
    print(f"Rows after dropping duplicates: {len(df):,}")
    
    # 3. Clean English and French text
    df["en_clean"] = df["en"].apply(lambda x: clean_sentence(x, is_french=False))
    df["fr_clean_raw"] = df["fr"].apply(lambda x: clean_sentence(x, is_french=True))
    
    # 4. Filter empty sentences
    df = df[(df["en_clean"].str.len() > 0) & (df["fr_clean_raw"].str.len() > 0)].copy()
    
    # 5. Filter by word length
    df["en_word_count"] = df["en_clean"].apply(lambda x: len(x.split()))
    df["fr_word_count"] = df["fr_clean_raw"].apply(lambda x: len(x.split()))
    
    df_filtered = df[
        (df["en_word_count"] <= max_len_en) & (df["fr_word_count"] <= max_len_fr)
    ].copy()
    print(f"Rows after sequence length filtering (en <= {max_len_en}, fr <= {max_len_fr}): {len(df_filtered):,}")
    
    # 6. Add special tokens <start> and <end> to French target
    df_filtered["fr_tagged"] = df_filtered["fr_clean_raw"].apply(
        lambda x: f"<start> {x} <end>"
    )
    
    return df_filtered


def create_tokenizers_and_sequences(
    df,
    max_len_en=15,
    max_len_fr=17,  # including <start> and <end>
    num_words_en=None,
    num_words_fr=None
):
    """
    Fit tokenizers on English and French text and prepare sequence tensors.
    """
    # English Tokenizer
    en_tokenizer = Tokenizer(filters="", oov_token="<unk>")
    en_tokenizer.fit_on_texts(df["en_clean"])
    
    # French Tokenizer
    fr_tokenizer = Tokenizer(filters="", oov_token="<unk>")
    fr_tokenizer.fit_on_texts(df["fr_tagged"])
    
    # Vocab sizes (1-indexed + 0 padding index)
    vocab_size_en = len(en_tokenizer.word_index) + 1
    vocab_size_fr = len(fr_tokenizer.word_index) + 1
    
    print(f"English Vocabulary Size: {vocab_size_en:,}")
    print(f"French Vocabulary Size: {vocab_size_fr:,}")
    
    # Convert sentences to integer sequences
    encoder_seqs = en_tokenizer.texts_to_sequences(df["en_clean"])
    decoder_seqs = fr_tokenizer.texts_to_sequences(df["fr_tagged"])
    
    # Pad encoder input
    encoder_input_data = pad_sequences(
        encoder_seqs, maxlen=max_len_en, padding="post"
    )
    
    # Create Teacher-Forcing Decoder Inputs and Targets
    # decoder_input: <start> je suis ... (drop last token <end>)
    # decoder_target: je suis ... <end> (drop first token <start>)
    decoder_input_seqs = [seq[:-1] for seq in decoder_seqs]
    decoder_target_seqs = [seq[1:] for seq in decoder_seqs]
    
    decoder_input_data = pad_sequences(
        decoder_input_seqs, maxlen=max_len_fr - 1, padding="post"
    )
    decoder_target_data = pad_sequences(
        decoder_target_seqs, maxlen=max_len_fr - 1, padding="post"
    )
    
    metadata = {
        "vocab_size_en": vocab_size_en,
        "vocab_size_fr": vocab_size_fr,
        "max_len_en": max_len_en,
        "max_len_fr": max_len_fr - 1,  # actual padded seq len for decoder input/target
        "start_token_id": fr_tokenizer.word_index.get("<start>", 1),
        "end_token_id": fr_tokenizer.word_index.get("<end>", 2),
        "unk_token_id": fr_tokenizer.word_index.get("<unk>", 3)
    }
    
    return (
        encoder_input_data,
        decoder_input_data,
        decoder_target_data,
        en_tokenizer,
        fr_tokenizer,
        metadata
    )


def save_artifacts(en_tokenizer, fr_tokenizer, metadata, artifacts_dir):
    """
    Save tokenizers and configuration metadata to disk.
    """
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(en_tokenizer, artifacts_path / "english_tokenizer.joblib")
    joblib.dump(fr_tokenizer, artifacts_path / "french_tokenizer.joblib")
    
    with open(artifacts_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Artifacts successfully saved to: {artifacts_path}")


def load_artifacts(artifacts_dir):
    """
    Load saved tokenizers and metadata configuration.
    """
    artifacts_path = Path(artifacts_dir)
    en_tokenizer = joblib.load(artifacts_path / "english_tokenizer.joblib")
    fr_tokenizer = joblib.load(artifacts_path / "french_tokenizer.joblib")
    
    with open(artifacts_path / "config.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    return en_tokenizer, fr_tokenizer, metadata
