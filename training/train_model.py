#!/usr/bin/env python3
"""
train_model.py

Builds and trains a single multi-author, author-conditioned LSTM text generator for LitMuse.

Outputs:
  - models/litmuse_tokenizer.pkl
  - models/author_encoder.pkl
  - models/litmuse_model.h5
"""

import os
import json
import pickle
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# -------------------------
# Config / Hyperparameters
# -------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]  # src/models -> project root
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "litmuse_dataset.jsonl"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

VOCAB_SIZE = 20000      # max words in tokenizer
OOV_TOKEN = "<OOV>"
SEQ_LEN = 40            # tokens per input (context length)
EMBED_DIM = 256
AUTHOR_EMB_DIM = 64
LSTM_UNITS = 512
BATCH_SIZE = 64
EPOCHS = 10
BUFFER_SIZE = 20000

# -------------------------
# Utilities
# -------------------------
def load_jsonl(path: Path) -> List[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def prepare_tokenizer(texts: List[str], num_words: int=VOCAB_SIZE, oov_token: str=OOV_TOKEN):
    tokenizer = Tokenizer(num_words=num_words, oov_token=oov_token, filters='')  # keep punctuation for style
    tokenizer.fit_on_texts(texts)
    return tokenizer

def build_sequences(tokenizer: Tokenizer, texts: List[str], seq_len: int=SEQ_LEN):
    """
    Convert each text into sliding input->target sequences.
    For each tokenized text [w1,w2,...,wN]:
      produce sequences where input is first seq_len tokens and target is next token.
    We'll pad shorter ones.
    """
    sequences = []
    for t in texts:
        tokens = tokenizer.texts_to_sequences([t])[0]
        if len(tokens) < 2:
            continue
        # sliding windows
        for i in range(1, len(tokens)):
            start = max(0, i - seq_len)
            input_seq = tokens[start:i]   # previous tokens
            target = tokens[i]            # next token
            sequences.append((input_seq, target))
    return sequences

def sequences_to_arrays(seqs, seq_len: int, pad_value: int=0):
    X = []
    y = []
    for inp, tgt in seqs:
        padded = pad_sequences([inp], maxlen=seq_len, padding='pre')[0]
        X.append(padded)
        y.append(tgt)
    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32)

# -------------------------
# Model Definition
# -------------------------
def make_model(vocab_size: int, seq_len: int, embed_dim: int, author_count: int,
               author_emb_dim: int, lstm_units: int) -> Model:
    # Inputs
    tokens_in = layers.Input(shape=(seq_len,), dtype="int32", name="tokens_in")
    author_in = layers.Input(shape=(1,), dtype="int32", name="author_in")

    # Token embeddings
    token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=True, name="token_emb")(tokens_in)

    # Author embedding -> repeat across time dimension
    a_emb = layers.Embedding(input_dim=author_count, output_dim=author_emb_dim, name="author_emb")(author_in)
    a_rep = layers.RepeatVector(seq_len)(layers.Reshape((author_emb_dim,))(a_emb))  # shape (batch, seq_len, author_emb_dim)

    # Concatenate token and author embeddings
    x = layers.Concatenate(axis=-1)([token_emb, a_rep])

    # LSTM stack
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(x)  # collapse to single vector
    x = layers.Dense(lstm_units, activation="relu")(x)
    # Final projection to vocab
    out = layers.Dense(vocab_size, activation="softmax")(x)

    model = Model(inputs=[tokens_in, author_in], outputs=out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["sparse_categorical_accuracy"])
    model.summary()
    return model

# -------------------------
# Generation / sampling
# -------------------------
def sample_with_temperature(preds: np.ndarray, temperature: float=1.0) -> int:
    preds = np.asarray(preds).astype("float64")
    if temperature <= 0.0:
        return int(np.argmax(preds))
    # temperature scaling
    preds = np.log(preds + 1e-12) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return int(np.random.choice(len(preds), p=preds))

def generate_text(model: Model, tokenizer: Tokenizer, author_encoder: LabelEncoder,
                  seed_text: str, author_name: str, seq_len: int = SEQ_LEN,
                  gen_len: int = 60, temperature: float = 1.0) -> str:
    inv_vocab = {v:k for k,v in tokenizer.word_index.items()}
    vocab_size = min(VOCAB_SIZE, len(tokenizer.word_index)+1)

    author_id = author_encoder.transform([author_name])[0]
    tokens = tokenizer.texts_to_sequences([seed_text])[0]
    for _ in range(gen_len):
        inp = pad_sequences([tokens[-seq_len:]], maxlen=seq_len, padding='pre')
        probs = model.predict([inp, np.array([[author_id]])], verbose=0)[0]  # shape (vocab_size,)
        # ensure probs length matches vocab_size
        # Keras tokenizer indexes start at 1; 0 reserved for padding -> our output dimension is vocab_size
        # If model uses vocab_size param, ensure consistent indexing
        next_idx = sample_with_temperature(probs, temperature=temperature)
        tokens.append(next_idx)
    # Convert tokens back to words (approximate)
    words = []
    for t in tokens:
        if t == 0:
            continue
        word = tokenizer.index_word.get(t, "")
        words.append(word)
    return " ".join(words)

# -------------------------
# Main training pipeline
# -------------------------
def main():
    print("Loading dataset...", DATA_FILE)
    data = load_jsonl(DATA_FILE)
    texts = [r["text"] for r in data]
    authors = [r["author"] for r in data]

    print("Encoding authors...")
    le = LabelEncoder()
    author_ids = le.fit_transform(authors)
    author_names = list(le.classes_)
    print(f"Found {len(author_names)} authors: {author_names}")

    print("Preparing tokenizer...")
    tokenizer = prepare_tokenizer(texts, VOCAB_SIZE, OOV_TOKEN)
    # Important: keep tokenizer.word_index and tokenizer.index_word
    print(f"Vocab size (fitted): {min(VOCAB_SIZE, len(tokenizer.word_index)+1)}")

    # Build sequences grouped by author
    print("Building input->target sequences (this may take a while)...")
    # We'll collect sequences with corresponding author ids
    seqs_with_auth = []
    for rec, a in tqdm(zip(texts, author_ids), total=len(texts)):
        # Optionally you can augment texts here
        s = build_sequences(tokenizer, [rec], seq_len=SEQ_LEN)
        # s is list of (input_seq, target)
        for inp, tgt in s:
            seqs_with_auth.append((inp, tgt, int(a)))

    random.shuffle(seqs_with_auth)
    print(f"Total sequences: {len(seqs_with_auth)}")

    # Convert to arrays in batches to avoid memory blowup
    X_tokens = []
    X_authors = []
    Y = []
    for inp, tgt, a in seqs_with_auth:
        padded = pad_sequences([inp], maxlen=SEQ_LEN, padding='pre')[0]
        X_tokens.append(padded)
        X_authors.append([a])
        Y.append(tgt)

    X_tokens = np.array(X_tokens, dtype=np.int32)
    X_authors = np.array(X_authors, dtype=np.int32)
    Y = np.array(Y, dtype=np.int32)

    print("Shapes:", X_tokens.shape, X_authors.shape, Y.shape)

    # Save tokenizer and author encoder
    with open(MODELS_DIR / "litmuse_tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    with open(MODELS_DIR / "author_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    # Build model
    model = make_model(vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN, embed_dim=EMBED_DIM,
                       author_count=len(author_names), author_emb_dim=AUTHOR_EMB_DIM,
                       lstm_units=LSTM_UNITS)

    # Create tf.data pipeline
    dataset = tf.data.Dataset.from_tensor_slices(((X_tokens, X_authors), Y))
    dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # Train
    ckpt = tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR / "litmuse_model.h5"),
                                              monitor="loss", save_best_only=True)
    history = model.fit(dataset, epochs=EPOCHS, callbacks=[ckpt])

    # Save the final model (weights + architecture)
    model.save(MODELS_DIR / "litmuse_model_final.h5")
    print("Training finished. Models saved to", MODELS_DIR)

    # Quick generation test
    sample_seed = texts[0][:200]
    sample_author = author_names[0]
    print("\n=== Sample generation ===")
    print("Seed:", sample_seed)
    print("Author:", sample_author)
    print(generate_text(model, tokenizer, le, sample_seed, sample_author, seq_len=SEQ_LEN, gen_len=40, temperature=0.8))


if __name__ == "__main__":
    main()
