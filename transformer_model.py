import os

# --- KROK 1: Obejście błędu MUX LOCK (CPU Only) ---
# To tymczasowo wymusza na TensorFlow użycie CPU i wyłącza akcelerację GPU (Metal),
# co powinno rozwiązać problem "mutex lock failed" na Macu.
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 
os.environ['MLX_VISIBLE_DEVICES'] = ''
# ---------------------------------------------------

import numpy as np
import tensorflow as tf
from tensorflow import keras
# Usunięto zdublowane/problematyczne importy.
# Używamy tylko:
# import tensorflow as tf
# from tensorflow import keras (dla skrótu keras.Sequential, keras.Model, itp.)
# Teraz będziemy odwoływać się do warstw jako 'keras.layers.XXX'

import pickle
import sys
from typing import Dict, Tuple

# --- 1. Konfiguracja i Ładowanie Danych ---

# Konfiguracja powinna być taka sama jak w model_training.py
MAX_SEQUENCE_LENGTH = 120    # Maksymalna długość sekwencji tokenów (Y)
MAX_POINTS_PER_FORMULA = 1000 # Maksymalna liczba punktów w sekwencji cech (X)
OUTPUT_VOCAB_SIZE = None     # Będziemy to ładować ze słownika

# Parametry Transformera (można dostosować)
EMBED_DIM = 256      # Wymiar osadzania
NUM_HEADS = 4        # Liczba głowic uwagi
FF_DIM = 512         # Wymiar wewnętrzny warstwy Feed-Forward
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3


def load_processed_data(data_dir='processed_data') -> Tuple:
    """Ładuje macierze NumPy i słowniki zapisane przez model_training.py."""
    global OUTPUT_VOCAB_SIZE

    print(f"--- Ładowanie danych z {data_dir} ---")
    
    # Sprawdzenie istnienia katalogu
    if not os.path.isdir(data_dir):
        print(f"BŁĄD: Nie znaleziono katalogu z danymi: '{data_dir}'. Upewnij się, że uruchomiłeś model_training.py.")
        sys.exit(1)
    
    # Ładowanie macierzy X i Y
    try:
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        X_validate = np.load(os.path.join(data_dir, 'X_validate.npy'))
        y_validate = np.load(os.path.join(data_dir, 'y_validate.npy'))
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy')) # Dodano zbiór testowy
    except FileNotFoundError as e:
        print(f"BŁĄD: Nie znaleziono jednego z plików NumPy. {e}")
        sys.exit(1)
        
    # Ładowanie słownika
    try:
        with open(os.path.join(data_dir, 'vocab_to_id.pkl'), 'rb') as f:
            vocab_to_id: Dict[str, int] = pickle.load(f)
        with open(os.path.join(data_dir, 'id_to_vocab.pkl'), 'rb') as f:
            id_to_vocab: Dict[int, str] = pickle.load(f)
    except FileNotFoundError as e:
        print(f"BŁĄD: Nie znaleziono jednego z plików słownika. {e}")
        sys.exit(1)

    OUTPUT_VOCAB_SIZE = len(vocab_to_id)
    print(f"✅ Załadowano dane. Rozmiar słownika: {OUTPUT_VOCAB_SIZE}")
    
    return X_train, y_train, X_validate, y_validate, X_test, y_test, vocab_to_id, id_to_vocab


# --- 2. Komponenty Transformera ---

def transformer_encoder_layer(inputs):
    """Standardowa warstwa Encoder Transformer."""
    # Multi-Head Attention
    attn_output = keras.layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=EMBED_DIM)(inputs, inputs)
    attn_output = keras.layers.Dropout(0.1)(attn_output)
    norm1 = keras.layers.LayerNormalization(epsilon=1e-6)(inputs + attn_output)
    
    # Feed Forward
    ffn_output = keras.Sequential([
        keras.layers.Dense(FF_DIM, activation="relu"),
        keras.layers.Dense(EMBED_DIM),
    ])(norm1)
    ffn_output = keras.layers.Dropout(0.1)(ffn_output)
    return keras.layers.LayerNormalization(epsilon=1e-6)(norm1 + ffn_output)


def transformer_decoder_layer(target, encoder_output):
    """Standardowa warstwa Decoder Transformer z dwoma blokami uwagi."""
    
    # 1. Masked Multi-Head Attention (Self-Attention)
    attn1 = keras.layers.MultiHeadAttention(
        num_heads=NUM_HEADS, key_dim=EMBED_DIM, 
        attention_axes=(1),
        # ZMIEŃ na 'causal=True' 
        causal=True # Maska przyczynowa (żeby dekoder nie widział przyszłych tokenów)
    )(target, target)
    attn1 = keras.layers.Dropout(0.1)(attn1)
    norm1 = keras.layers.LayerNormalization(epsilon=1e-6)(target + attn1)

    # 2. Multi-Head Attention (Encoder-Decoder Attention)
    attn2 = keras.layers.MultiHeadAttention(num_heads=NUM_HEADS, key_dim=EMBED_DIM)(norm1, encoder_output)
    attn2 = keras.layers.Dropout(0.1)(attn2)
    norm2 = keras.layers.LayerNormalization(epsilon=1e-6)(norm1 + attn2)
    
    # 3. Feed Forward
    ffn_output = keras.Sequential([
        keras.layers.Dense(FF_DIM, activation="relu"),
        keras.layers.Dense(EMBED_DIM),
    ])(norm2)
    ffn_output = keras.layers.Dropout(0.1)(ffn_output)
    return keras.layers.LayerNormalization(epsilon=1e-6)(norm2 + ffn_output)

# --- 3. Główny Model HMER Transformer ---

def build_hmer_transformer_model() -> keras.Model:
    """Buduje model Seq2Seq Transformer dla HMER."""
    
    # ------------------ ENCODER INPUT (Stroke Data) ------------------
    encoder_input = keras.Input(shape=(MAX_POINTS_PER_FORMULA, 3), name='encoder_input')
    
    x = keras.layers.Conv1D(EMBED_DIM, kernel_size=3, padding="same", activation="relu")(encoder_input)
    x = PositionalEmbedding(MAX_POINTS_PER_FORMULA, EMBED_DIM)(x) 
    
    for _ in range(NUM_ENCODER_LAYERS):
        x = transformer_encoder_layer(x)
        
    encoder_output = x
    
    # ------------------ DECODER INPUT (Label Sequence) ------------------
    decoder_input = keras.Input(shape=(MAX_SEQUENCE_LENGTH,), name='decoder_input')
    
    y = keras.layers.Embedding(OUTPUT_VOCAB_SIZE, EMBED_DIM)(decoder_input)
    y = PositionalEmbedding(MAX_SEQUENCE_LENGTH, EMBED_DIM)(y)
    
    for _ in range(NUM_DECODER_LAYERS):
        y = transformer_decoder_layer(y, encoder_output)
        
    decoder_output = keras.layers.Dense(OUTPUT_VOCAB_SIZE, activation="softmax")(y)
    
    return keras.Model(inputs=[encoder_input, decoder_input], outputs=decoder_output, name='hmer_transformer')


# --- 4. Dodatkowa Warstwa: Position Embedding ---
class PositionalEmbedding(keras.layers.Layer):
    """Warstwa osadzania pozycji (Position Embedding) niezbędna w Transformerach."""
    
    def __init__(self, sequence_length, output_dim, **kwargs):
        super().__init__(**kwargs)
        self.position_embedding = keras.layers.Embedding(
            input_dim=sequence_length, 
            output_dim=output_dim
        )
        self.sequence_length = sequence_length
        self.output_dim = output_dim

    def call(self, inputs):
        # inputs.shape to (batch_size, seq_len, embed_dim)
        positions = tf.range(start=0, limit=tf.shape(inputs)[1], delta=1)
        embedded_positions = self.position_embedding(positions)
        return inputs + embedded_positions

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "output_dim": self.output_dim,
        })
        return config


# --- 5. Główna Funkcja Treningowa ---

def main():
    
    # 1. Ładowanie danych (dodano zbiór testowy)
    X_train, y_train, X_validate, y_validate, X_test, y_test, vocab_to_id, _ = load_processed_data()

    # 2. Przygotowanie danych dla Transformera (przesunięcie Y)
    
    decoder_input_train = y_train[:, :-1]
    decoder_output_train = y_train[:, 1:]
    decoder_input_validate = y_validate[:, :-1]
    decoder_output_validate = y_validate[:, 1:]
    
    # Przygotowanie danych testowych
    decoder_input_test = y_test[:, :-1]
    decoder_output_test = y_test[:, 1:]
    
    # 3. Budowa i kompilacja modelu
    # Ponownie ładujemy najlepsze wagi po zakończeniu EarlyStopping
    model = build_hmer_transformer_model()
    
    pad_token_id = vocab_to_id.get('<PAD>', 0)
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(
            from_logits=False,
            ignore_class_id=pad_token_id 
        ),
        metrics=['accuracy']
    )
    
    model.summary()

    # 4. Trening
    print("\n--- Rozpoczęcie treningu ---")
    
    history = model.fit(
        [X_train, decoder_input_train],
        decoder_output_train,
        validation_data=([X_validate, decoder_input_validate], decoder_output_validate),
        batch_size=32,
        epochs=50,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint('hmer_transformer.keras', save_best_only=True)
        ]
    )
    
    print("\n--- Trening zakończony ---")
    
    # 5. EWALUACJA MODELU NA ZBIORZE TESTOWYM
    print("\n==============================================")
    print("⭐ EWALUACJA NA ZBIORZE TESTOWYM ⭐")
    print("==============================================")
    
    # Wczytanie najlepszych wag zapisanych przez ModelCheckpoint (jeśli był użyty)
    try:
        best_model = keras.models.load_model('hmer_transformer.keras', 
                                              custom_objects={'PositionalEmbedding': PositionalEmbedding})
    except Exception as e:
        print(f"OSTRZEŻENIE: Nie udało się załadować najlepszego modelu. Używanie ostatniego stanu. Błąd: {e}")
        best_model = model

    # Ocena na zbiorze testowym
    loss, accuracy = best_model.evaluate(
        [X_test, decoder_input_test],
        decoder_output_test,
        verbose=1
    )
    
    print("\n----------------------------------------------")
    print(f"✅ Dokładność (Accuracy) na zbiorze testowym: {accuracy:.4f}")
    print(f"   Strata (Loss) na zbiorze testowym: {loss:.4f}")
    print("----------------------------------------------")


if __name__ == "__main__":
    main()