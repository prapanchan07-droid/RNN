import os
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.preprocessing import clean_sentence, load_artifacts


class Seq2SeqTranslator:
    def __init__(self, models_dir="models", artifacts_dir="artifacts"):
        self.models_dir = Path(models_dir)
        self.artifacts_dir = Path(artifacts_dir)
        
        # Load artifacts
        self.en_tokenizer, self.fr_tokenizer, self.metadata = load_artifacts(
            self.artifacts_dir
        )
        
        # Load models
        self.encoder_model = load_model(str(self.models_dir / "encoder_model.h5"), compile=False)
        self.decoder_model = load_model(str(self.models_dir / "decoder_model.h5"), compile=False)
        
        # Extract metadata
        self.max_len_en = self.metadata["max_len_en"]
        self.max_len_fr = self.metadata["max_len_fr"]
        self.start_token_id = self.metadata["start_token_id"]
        self.end_token_id = self.metadata["end_token_id"]
        self.unk_token_id = self.metadata.get("unk_token_id", 3)
        
        # Reverse-lookup dictionary for French tokenizer
        self.reverse_fr_word_index = self.fr_tokenizer.index_word

    def translate(self, english_text):
        """
        Autoregressively translate an English sentence to French.
        """
        if not english_text or not isinstance(english_text, str):
            return ""
            
        # 1. Clean English sentence
        clean_en = clean_sentence(english_text, is_french=False)
        if not clean_en:
            return ""
            
        # 2. Tokenize and pad input
        seq = self.en_tokenizer.texts_to_sequences([clean_en])
        padded_seq = pad_sequences(seq, maxlen=self.max_len_en, padding="post")
        
        # 3. Obtain initial Encoder states
        states_value = self.encoder_model.predict(padded_seq, verbose=0)
        
        # 4. Target sequence starts with <start> token
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = self.start_token_id
        
        # 5. Autoregressive Decoding Loop
        stop_condition = False
        decoded_words = []
        
        while not stop_condition:
            output_tokens, h, c = self.decoder_model.predict(
                [target_seq] + states_value, verbose=0
            )
            
            # Predict highest probability token
            sampled_token_index = int(np.argmax(output_tokens[0, -1, :]))
            sampled_word = self.reverse_fr_word_index.get(sampled_token_index, "")
            
            # Check stop criteria
            if (
                sampled_token_index == self.end_token_id
                or len(decoded_words) >= self.max_len_fr
                or not sampled_word
            ):
                stop_condition = True
            else:
                if sampled_word not in ["<start>", "<end>", "<unk>"]:
                    decoded_words.append(sampled_word)
                    
            # Update target token for next step
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = sampled_token_index
            
            # Update states
            states_value = [h, c]
            
        # Format output string cleanly
        translated_sentence = " ".join(decoded_words)
        
        # Clean up space before punctuation
        translated_sentence = (
            translated_sentence
            .replace(" ?", "?")
            .replace(" !", "!")
            .replace(" .", ".")
            .replace(" ,", ",")
            .replace(" ' ", "'")
        )
        return translated_sentence.capitalize()


# Reusable global function
_translator_instance = None

def translate_sentence(text, models_dir="models", artifacts_dir="artifacts"):
    global _translator_instance
    if _translator_instance is None:
        _translator_instance = Seq2SeqTranslator(models_dir, artifacts_dir)
    return _translator_instance.translate(text)
