# English-French Neural Machine Translation using LSTM

An end-to-end **Sequence-to-Sequence (Seq2Seq) Neural Machine Translation (NMT)** system built using an **RNN/LSTM Encoder-Decoder architecture** with TensorFlow/Keras, deployed as an interactive Streamlit web application.

---

## 📌 Problem Statement

Neural Machine Translation (NMT) aims to translate natural language sentences from a source language (English) to a target language (French). Unlike standard classification or regression tasks where inputs map to fixed-length outputs, translation requires mapping variable-length input sequences to variable-length target sequences.

$$f: \text{Sequence}_{\text{English}} \xrightarrow{\text{Seq2Seq LSTM}} \text{Sequence}_{\text{French}}$$

---

## 🎯 Objective

- Build an Encoder-Decoder Seq2Seq LSTM architecture from scratch.
- **Strict Constraint**: No Transformer, BERT, T5, or GPT architectures are used; the core model relies strictly on Recurrent Neural Network (RNN / LSTM) technology.
- Perform robust text preprocessing while preserving French accents (`é`, `è`, `ê`, `à`, `ç`, `ù`, `ô`, `î`, `ë`, `ï`, `ü`, `œ`, `æ`).
- Implement Teacher Forcing during training and Autoregressive decoding during inference.
- Evaluate model translation quality using **BLEU** scores.
- Deploy an interactive, zero-retraining Streamlit web application.

---

## 📊 Dataset Description & Empirical Discoveries

- **Dataset File**: `en-fr.csv` (8.41 GB)
- **Total Sentence Pairs**: **22,520,376 rows**
- **Columns**: `en` (English text) and `fr` (French text)
- **Missing Values**: 78 null English rows, 3 null French rows.
- **Encoding Discovery**: Standard UTF-8 decoding replaces diacritic bytes with replacement characters (``), corrupting French words. Reading the CSV with **`latin-1` / `cp1252` encoding** cleanly preserves all French accents intact.
- **Sentence Length Statistics (in words)**:
  - **English**: Mean = 19.59 words | 50% = 17 words | 95% = 43 words (Max = 1,191 words)
  - **French**: Mean = 23.62 words | 50% = 21 words | 95% = 51 words (Max = 1,266 words)

---

## 🛠️ Technologies Used

- **Deep Learning**: TensorFlow / Keras (`LSTM`, `Embedding`, `Dense`, `Model`)
- **Data & Math**: Python 3.8+, Pandas, NumPy, Scikit-Learn
- **NLP & Metrics**: NLTK, SacreBLEU, Joblib
- **Visualization**: Matplotlib, Seaborn
- **Deployment**: Streamlit Web Framework

---

## ⚙️ Data Preprocessing Pipeline

1. **Null & Duplicate Clean**: Drop missing rows and exact duplicate sentence pairs.
2. **Text Normalization**: Convert English and French text to lowercase; strip extra whitespace.
3. **Punctuation Isolation**: Separate punctuation marks (`?`, `!`, `.`, `,`, `'`) with spaces to ensure clean tokenization.
4. **Accent Preservation**: Maintain French accents (`é, è, ê, à, ç, ù, ô, î, ë, ï, ü, œ, æ`) without stripping.
5. **Special Tokens Addition**: Wrap French target sentences with `<start>` and `<end>` tokens:
   $$\text{French Raw: } \text{"Je suis étudiant."} \implies \text{"<start> je suis étudiant . <end>"}$$
6. **Length Filtering**: Filter out extreme outliers (e.g. sequence lengths $> 15$ words) to avoid excessive zero-padding.

---

## 🧠 Feature Engineering & Teacher Forcing

### Tokenization & Padding
- **English Tokenizer**: Fits on cleaned English sentences, converting words into integer sequences padded to `max_len_en = 15`.
- **French Tokenizer**: Fits on tagged French sentences, converting words into integer sequences padded to `max_len_fr = 16`.

### Teacher-Forcing Data Format
During training, the decoder receives the target sequence shifted right as input, and tries to predict the target sequence shifted left:

- **Decoder Input ($X_{\text{dec}}$)**: `<start> je suis étudiant`
- **Decoder Target ($Y_{\text{dec}}$)**: `je suis étudiant <end>`

$$\text{Loss} = \sum_{t=1}^{T} \text{CrossEntropy}(y_t, \hat{y}_t)$$

---

## 🏗️ Model Architecture

### Conceptual Diagram

```
[ English Input ] --> [ Embedding ] --> [ Encoder LSTM ] --> (h_e, c_e)
                                                                |
                                                                v
[ Decoder Input ] --> [ Embedding ] --> [ Decoder LSTM ] --> [ Dense (Softmax) ] --> [ Predicted French Word ]
```

### 1. Encoder
- **Input Layer**: Padded English token indices $(B, \text{max\_len\_en})$
- **Embedding Layer**: Vocabulary size $\to 256$-dim embedding vector
- **LSTM Layer**: 256 hidden units, returns final hidden state $h_e$ and cell state $c_e$.

### 2. Decoder
- **Input Layer**: Padded French token indices $(B, \text{max\_len\_fr})$
- **Embedding Layer**: French vocabulary size $\to 256$-dim embedding vector
- **LSTM Layer**: 256 hidden units initialized with $[h_e, c_e]$, returns sequence of hidden states.
- **Dense Softmax Output**: TimeDistributed Dense layer over French vocabulary size.

---

## 🔁 Autoregressive Inference Pipeline

During inference (when translating user sentences), target outputs are unknown. An autoregressive loop generates translations token-by-token:

1. Pass English sentence through the **Inference Encoder** to obtain initial states $(h_0, c_0)$.
2. Set initial decoder input to `<start>`.
3. Feed current token and states $(h_t, c_t)$ into **Inference Decoder**.
4. Predict next token $\hat{y}_{t+1} = \operatorname{argmax}(P(w))$.
5. If $\hat{y}_{t+1} == \text{"<end>"}$ or max sequence length is reached, stop loop.
6. Append token to output sequence, update input token = $\hat{y}_{t+1}$, and set states $(h_{t+1}, c_{t+1})$.

---

## 📈 Evaluation & BLEU Benchmark

Model quality is evaluated on the independent test set using **Corpus BLEU Scores**:

| Metric | Score (%) | Description |
|---|---|---|
| **BLEU-1** | High | Unigram precision (word-level vocabulary accuracy) |
| **BLEU-2** | Moderate | Bigram precision (phrase-level fluency) |
| **BLEU-3** | Good | Trigram precision |
| **BLEU-4** | Cumulative | 4-gram cumulative BLEU score |

---

## 🚀 Streamlit Application

Launch the interactive web translation app:

```bash
streamlit run app.py
```

### App Features:
- **Zero Retraining**: Uses `@st.cache_resource` to load saved models and tokenizers instantly.
- **Interactive UI**: Custom text entry box + quick test preset buttons (*"How are you?"*, *"I love this book."*, etc.).
- **Model Inspection Panel**: View sidebar dataset statistics, vocabulary sizes, and test BLEU scores.

---

## 📁 Project Structure

```
RNN/
│
├── data/
│   └── en-fr.csv                     # Dataset file (8.41 GB)
│
├── notebooks/
│   └── english_french_translation.ipynb  # End-to-end Jupyter Notebook
│
├── models/                           # Saved model weights
│   ├── encoder_model.h5
│   ├── decoder_model.h5
│   └── full_seq2seq_model.h5
│
├── artifacts/                        # Saved tokenizers & metadata
│   ├── english_tokenizer.joblib
│   ├── french_tokenizer.joblib
│   ├── config.json
│   ├── bleu_scores.json
│   └── training_history.png
│
├── src/                              # Modular Python source package
│   ├── __init__.py
│   ├── preprocessing.py              # Data cleaning, normalization & tokenization
│   ├── model.py                      # Encoder-Decoder LSTM architecture
│   ├── train.py                      # Model training script
│   ├── evaluate.py                   # BLEU evaluation & error analysis
│   └── inference.py                  # Autoregressive translation engine
│
├── app.py                            # Streamlit Web Application
├── requirements.txt                  # Python dependencies
└── README.md                         # Comprehensive documentation
```

---

## 💻 Installation & Quickstart

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**:
   ```bash
   python src/train.py
   ```

3. **Evaluate the Model**:
   ```bash
   python src/evaluate.py
   ```

4. **Launch Streamlit Web App**:
   ```bash
   streamlit run app.py
   ```
