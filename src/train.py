import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from src.preprocessing import (
    load_and_preprocess_dataset,
    create_tokenizers_and_sequences,
    save_artifacts
)
from src.model import build_seq2seq_model, build_inference_models


def train_translation_model(
    csv_path="en-fr.csv",
    max_samples=100000,
    max_len_en=15,
    max_len_fr=15,
    embedding_dim=256,
    latent_dim=256,
    batch_size=64,
    epochs=15,
    models_dir="models",
    artifacts_dir="artifacts"
):
    """
    End-to-end training pipeline for English-to-French Seq2Seq LSTM translation model.
    """
    # Fix random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # 1. Load & Preprocess Data
    df = load_and_preprocess_dataset(
        csv_path=csv_path,
        max_samples=max_samples,
        max_len_en=max_len_en,
        max_len_fr=max_len_fr,
        encoding="latin-1"
    )
    
    # 2. Tokenize & Format Sequences
    # max_len_fr + 2 to account for <start> and <end> tokens
    (
        encoder_input_data,
        decoder_input_data,
        decoder_target_data,
        en_tokenizer,
        fr_tokenizer,
        metadata
    ) = create_tokenizers_and_sequences(
        df,
        max_len_en=max_len_en,
        max_len_fr=max_len_fr + 2
    )
    
    # Save tokenizers & config artifacts immediately
    save_artifacts(en_tokenizer, fr_tokenizer, metadata, artifacts_dir)
    
    # 3. Train / Validation / Test Split (80% / 10% / 10%)
    indices = np.arange(len(encoder_input_data))
    train_idx, val_test_idx = train_test_split(
        indices, test_size=0.20, random_state=42
    )
    val_idx, test_idx = train_test_split(
        val_test_idx, test_size=0.50, random_state=42
    )
    
    # Save test set index split for separate evaluation
    test_df = df.iloc[test_idx].copy()
    test_df.to_csv(Path(artifacts_dir) / "test_set_sample.csv", index=False)
    print(f"Dataset Split -> Train: {len(train_idx):,}, Val: {len(val_idx):,}, Test: {len(test_idx):,}")
    
    X_enc_train, X_dec_train, Y_dec_train = (
        encoder_input_data[train_idx],
        decoder_input_data[train_idx],
        decoder_target_data[train_idx]
    )
    X_enc_val, X_dec_val, Y_dec_val = (
        encoder_input_data[val_idx],
        decoder_input_data[val_idx],
        decoder_target_data[val_idx]
    )
    
    # 4. Build Seq2Seq Model
    vocab_size_en = metadata["vocab_size_en"]
    vocab_size_fr = metadata["vocab_size_fr"]
    seq_len_en = metadata["max_len_en"]
    seq_len_fr = metadata["max_len_fr"]
    
    (
        model,
        encoder_inputs,
        encoder_states,
        decoder_inputs,
        decoder_embedding_layer,
        decoder_lstm_layer,
        decoder_dense_layer
    ) = build_seq2seq_model(
        vocab_size_en=vocab_size_en,
        vocab_size_fr=vocab_size_fr,
        max_len_en=seq_len_en,
        max_len_fr=seq_len_fr,
        embedding_dim=embedding_dim,
        latent_dim=latent_dim
    )
    
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    
    # 5. Callbacks
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = str(models_path / "seq2seq_model.h5")
    
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ModelCheckpoint(filepath=checkpoint_file, monitor="val_loss", save_best_only=True, verbose=1)
    ]
    
    # 6. Fit Model
    print("Starting Model Training...")
    history = model.fit(
        x=[X_enc_train, X_dec_train],
        y=Y_dec_train,
        validation_data=([X_enc_val, X_dec_val], Y_dec_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks
    )
    
    # 7. Save Inference Sub-Models
    encoder_model, decoder_model = build_inference_models(
        model,
        encoder_inputs,
        encoder_states,
        decoder_inputs,
        decoder_embedding_layer,
        decoder_lstm_layer,
        decoder_dense_layer,
        latent_dim=latent_dim
    )
    
    encoder_model.save(str(models_path / "encoder_model.h5"))
    decoder_model.save(str(models_path / "decoder_model.h5"))
    model.save(str(models_path / "full_seq2seq_model.h5"))
    print(f"All model components saved to: {models_path}")
    
    # 8. Plot Training Curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss", linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation Loss", linewidth=2)
    plt.title("Seq2Seq LSTM Loss", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Sparse Categorical Crossentropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Train Accuracy", linewidth=2)
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    plt.title("Seq2Seq LSTM Accuracy", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    
    plt.tight_layout()
    history_plot_path = Path(artifacts_dir) / "training_history.png"
    plt.savefig(history_plot_path, dpi=300)
    plt.close()
    print(f"Saved training history plot to: {history_plot_path}")
    
    return history, model, encoder_model, decoder_model


if __name__ == "__main__":
    train_translation_model()
