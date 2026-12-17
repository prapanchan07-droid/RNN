import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense


def build_seq2seq_model(
    vocab_size_en,
    vocab_size_fr,
    max_len_en,
    max_len_fr,
    embedding_dim=256,
    latent_dim=256
):
    """
    Build training Seq2Seq LSTM Encoder-Decoder model.
    """
    # -------------------------------------------------------------
    # ENCODER
    # -------------------------------------------------------------
    encoder_inputs = Input(shape=(max_len_en,), name="encoder_inputs")
    encoder_embedding_layer = Embedding(
        input_dim=vocab_size_en,
        output_dim=embedding_dim,
        mask_zero=True,
        name="encoder_embedding"
    )
    encoder_embedding = encoder_embedding_layer(encoder_inputs)
    
    encoder_lstm_layer = LSTM(
        latent_dim,
        return_state=True,
        name="encoder_lstm"
    )
    encoder_outputs, state_h, state_c = encoder_lstm_layer(encoder_embedding)
    encoder_states = [state_h, state_c]

    # -------------------------------------------------------------
    # DECODER (Teacher Forcing)
    # -------------------------------------------------------------
    decoder_inputs = Input(shape=(max_len_fr,), name="decoder_inputs")
    decoder_embedding_layer = Embedding(
        input_dim=vocab_size_fr,
        output_dim=embedding_dim,
        mask_zero=True,
        name="decoder_embedding"
    )
    decoder_embedding = decoder_embedding_layer(decoder_inputs)
    
    decoder_lstm_layer = LSTM(
        latent_dim,
        return_sequences=True,
        return_state=True,
        name="decoder_lstm"
    )
    decoder_outputs, _, _ = decoder_lstm_layer(
        decoder_embedding, initial_state=encoder_states
    )
    
    decoder_dense_layer = Dense(
        vocab_size_fr, activation="softmax", name="decoder_dense"
    )
    decoder_outputs = decoder_dense_layer(decoder_outputs)

    # -------------------------------------------------------------
    # FULL SEQ2SEQ TRAINING MODEL
    # -------------------------------------------------------------
    training_model = Model(
        inputs=[encoder_inputs, decoder_inputs],
        outputs=decoder_outputs,
        name="seq2seq_lstm_nmt"
    )
    
    return (
        training_model,
        encoder_inputs,
        encoder_states,
        decoder_inputs,
        decoder_embedding_layer,
        decoder_lstm_layer,
        decoder_dense_layer
    )


def build_inference_models(
    training_model,
    encoder_inputs,
    encoder_states,
    decoder_inputs,
    decoder_embedding_layer,
    decoder_lstm_layer,
    decoder_dense_layer,
    latent_dim=256
):
    """
    Construct standalone Encoder and Decoder models for autoregressive inference.
    """
    # 1. Encoder Model: Takes English sequence, returns hidden & cell states
    encoder_model = Model(
        inputs=encoder_inputs,
        outputs=encoder_states,
        name="inference_encoder"
    )

    # 2. Decoder Model: Takes single token and states, returns next word distribution & updated states
    decoder_state_input_h = Input(shape=(latent_dim,), name="input_state_h")
    decoder_state_input_c = Input(shape=(latent_dim,), name="input_state_c")
    decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

    decoder_single_input = Input(shape=(1,), name="single_token_input")
    decoder_single_emb = decoder_embedding_layer(decoder_single_input)

    decoder_single_outputs, state_h2, state_c2 = decoder_lstm_layer(
        decoder_single_emb, initial_state=decoder_states_inputs
    )
    decoder_states2 = [state_h2, state_c2]
    decoder_single_outputs = decoder_dense_layer(decoder_single_outputs)

    decoder_model = Model(
        inputs=[decoder_single_input] + decoder_states_inputs,
        outputs=[decoder_single_outputs] + decoder_states2,
        name="inference_decoder"
    )

    return encoder_model, decoder_model
