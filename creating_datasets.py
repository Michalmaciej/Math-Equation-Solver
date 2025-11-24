import numpy as np
import os
import sys
from typing import Dict, List, Tuple
import pickle

# Ustawienie ścieżki, aby importy działały poprawnie
# Wymaga, aby symbols_recognition.py i glosses_parse.py były w tym samym katalogu.
# Jeśli pliki są w innym miejscu, może być konieczna modyfikacja sys.path.

try:
    # --- 1. Importowanie funkcji z innych plików ---
    from inkml_parse import parse_inkml, preprocess_strokes_for_ml
    from glosses_parse import (
        parse_crohme_labels, 
        build_vocabulary, 
        tokenize_and_pad
    )
except ImportError as e:
    print("----------------------------------------------------------------------")
    print("BŁĄD IMPORTU: Upewnij się, że pliki symbols_recognition.py i glosses_parse.py")
    print("znajdują się w tym samym katalogu co model_training.py.")
    print(f"Szczegóły: {e}")
    print("----------------------------------------------------------------------")
    sys.exit(1)


# --- 2. Konfiguracja Globalna ---

# ŚCIEŻKA 1: Gdzie są pliki TXT (w tym samym folderze co skrypt)
TXT_ROOT_DIR = "./" 

# ŚCIEŻKA 2: Gdzie są zagnieżdżone foldery z plikami InkML (test, train, valid)
# Zgodnie z Twoją strukturą, to jest ścieżka do FOLDERU NAD FOLDERAMI test/ train/ valid/
INKML_ROOT_DIR = "crohme2019/crohme2019/" 

# Pliki etykiet (nazwy plików)
TRAIN_LABELS_FILE = 'crohme2019_train.txt'
VALID_LABELS_FILE = 'crohme2019_valid.txt'
TEST_LABELS_FILE = 'crohme2019_test.txt'

# MAPOWANIE: Nazwa pliku etykiet do oczekiwanego podfolderu InkML
SUBFOLDER_MAP = {
    TRAIN_LABELS_FILE: 'train',
    VALID_LABELS_FILE: 'valid', 
    TEST_LABELS_FILE: 'test'
}
# Hiperparametry dla zbioru danych (dla paddingu)
MAX_SEQUENCE_LENGTH = 120    # Maksymalna długość sekwencji tokenów (Y)
MAX_POINTS_PER_FORMULA = 1000 # Maksymalna liczba punktów w sekwencji cech (X)


# --- 3. Funkcja Ładowania i Parsowania Całego Zestawu Danych ---

def load_and_process_dataset(labels_file_name: str) -> List[Dict]:
    """Ładuje surowe dane (strokes i formula), używając oddzielnych ścieżek dla TXT i InkML."""
    
    print(f"\n--- Ładowanie i parsowanie danych z: {labels_file_name} ---")
    
    # Używamy TXT_ROOT_DIR do znalezienia pliku z etykietami
    labels_file_path = os.path.join(TXT_ROOT_DIR, labels_file_name)
    
    # Krok 1: Parsowanie etykiet (Y)
    labels_map = parse_crohme_labels(labels_file_path)
    
    subfolder_name = SUBFOLDER_MAP.get(labels_file_name, '')
    if not subfolder_name:
         print(f"BŁĄD: Brak zdefiniowanego podfolderu dla pliku etykiet: {labels_file_name}")
         return []

    dataset = []
    
    for relative_path, formula_tokens in labels_map.items():
        
        filename_only = os.path.basename(relative_path)

        # Konstruujemy ścieżkę InkML: INKML_ROOT_DIR / subfolder_name / filename_only
        full_inkml_path = os.path.join(INKML_ROOT_DIR, subfolder_name, filename_only)
        
        # Ostateczne sprawdzenie i ewentualny fallback na ścieżkę wprost z pliku TXT
        # Ponieważ TXT może zawierać 'crohme2019/train/...' a nasz INKML_ROOT_DIR to 'crohme2019/crohme2019/'
        # Ten fallback może być skomplikowany, skupmy się na poprawnej ścieżce bezpośredniej:
        
        if not os.path.exists(full_inkml_path):
            print(f"OSTRZEŻENIE: Nie znaleziono pliku InkML w oczekiwanej ścieżce: {full_inkml_path}. Pomięto.")
            continue

        # Krok 2: Parsowanie danych wektorowych InkML (X)
        strokes = parse_inkml(full_inkml_path)
        
        if strokes:
            dataset.append({
                'inkml_path': full_inkml_path,
                'tokens': formula_tokens,
                'strokes': strokes
            })
            
    print(f"Pomyślnie załadowano {len(dataset)} przykładów z pliku {labels_file_name}.")
    return dataset

# --- 4. Funkcja do Obliczania Globalnych Statystyk Normalizacyjnych (Krok 1.1 C) ---

def compute_normalization_stats(train_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Oblicza średnią i odchylenie standardowe dla cech Delta X i Delta Y na zbiorze treningowym."""
    
    print("\n--- Obliczanie statystyk normalizacyjnych (Krok 1.1 C) ---")
    
    all_delta_x = []
    all_delta_y = []

    for item in train_data:
        features = preprocess_strokes_for_ml(item['strokes'])
        
        if features.size > 0:
            # Kolumny 0 i 1 to Delta X i Delta Y
            all_delta_x.extend(features[:, 0])
            all_delta_y.extend(features[:, 1])

    if not all_delta_x or not all_delta_y:
        raise ValueError("Zbiór treningowy jest pusty! Nie można obliczyć statystyk.")

    all_delta_x = np.array(all_delta_x)
    all_delta_y = np.array(all_delta_y)
    
    mean = np.array([np.mean(all_delta_x), np.mean(all_delta_y)], dtype=np.float32)
    std = np.array([np.std(all_delta_x), np.std(all_delta_y)], dtype=np.float32)
    
    print(f"Średnia (DX, DY): {mean}")
    print(f"Odchylenie (DX, DY): {std}")
    
    # Zapobieganie dzieleniu przez zero lub bardzo małe wartości
    std[std < 1e-6] = 1.0 
    
    return mean, std

# --- 5. Funkcja Przetwarzania Końcowego i Tworzenia Macierzy ---

def create_ml_matrices(
    dataset: List[Dict], 
    vocab_to_id: Dict[str, int], 
    mean: np.ndarray, 
    std: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Tworzy gotowe macierze wejściowe (X) i wyjściowe (Y) dla modelu ML."""
    
    X_list = []
    Y_list = []
    
    for item in dataset:
        # A. Przetwarzanie i normalizacja cech wejściowych (X)
        features = preprocess_strokes_for_ml(item['strokes'])
        
        # Filtrowanie zbyt długich sekwencji rysunkowych
        if features.shape[0] > MAX_POINTS_PER_FORMULA:
            continue
            
        # Normalizacja (Standaryzacja Z-score)
        normalized_features = features.copy()
        # Normalizujemy tylko Delta X i Delta Y (kolumny 0 i 1). EoS (kolumna 2) zostaje 0/1.
        normalized_features[:, :2] = (normalized_features[:, :2] - mean) / std
        
        # Wypełnianie (Padding) macierzy X do MAX_POINTS_PER_FORMULA
        padding_needed_x = MAX_POINTS_PER_FORMULA - normalized_features.shape[0]
        if padding_needed_x > 0:
            pad_x = np.zeros((padding_needed_x, 3), dtype=np.float32)
            normalized_features = np.vstack([normalized_features, pad_x])
        
        # Cięcie (jeśli sekwencja jest idealnie równa max_len, nic się nie dzieje)
        X_list.append(normalized_features[:MAX_POINTS_PER_FORMULA])
        
        # B. Tokenizacja i padding etykiet wyjściowych (Y)
        token_ids = tokenize_and_pad(item['tokens'], vocab_to_id, MAX_SEQUENCE_LENGTH)
        Y_list.append(token_ids)

    # Konwersja na ostateczne macierze NumPy
    return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.int32)


# --- 6. GŁÓWNA FUNKCJA TRENINGOWA ---

def main():
    # 1. Ładowanie i parsowanie wszystkich surowych zbiorów
    raw_train = load_and_process_dataset(TRAIN_LABELS_FILE)
    raw_validate = load_and_process_dataset(VALID_LABELS_FILE)
    raw_test = load_and_process_dataset(TEST_LABELS_FILE)
    
    # 2. Budowa Słownika (na podstawie WSZYSTKICH danych, dla kompletności)
    all_tokens = [item['tokens'] for dataset in [raw_train, raw_validate, raw_test] for item in dataset]
    vocab_to_id, id_to_vocab = build_vocabulary(all_tokens)
    
    # 3. Obliczanie Globalnych Statystyk Normalizacyjnych (TYLKO na zbiorze treningowym)
    mean_stats, std_stats = compute_normalization_stats(raw_train)

    # 4. Tworzenie gotowych macierzy (X, Y)
    print("\n--- Tworzenie macierzy treningowych (X_train, y_train) ---")
    X_train, y_train = create_ml_matrices(raw_train, vocab_to_id, mean_stats, std_stats)

    print("\n--- Tworzenie macierzy walidacyjnych (X_validate, y_validate) ---")
    X_validate, y_validate = create_ml_matrices(raw_validate, vocab_to_id, mean_stats, std_stats)

    print("\n--- Tworzenie macierzy testowych (X_test, y_test) ---")
    X_test, y_test = create_ml_matrices(raw_test, vocab_to_id, mean_stats, std_stats)

    # 5. Podsumowanie Wyników
    print("\n==============================================")
    print("✅ Gotowe zestawy danych do treningu modelu ML:")
    print("==============================================")
    print(f"Rozmiar słownika (Vocabulary): {len(vocab_to_id)}")
    print(f"Kształt X_train (cechy): {X_train.shape} (Przykłady, Punkty, Cechy: 3)")
    print(f"Kształt y_train (etykiety): {y_train.shape} (Przykłady, Tokeny)")
    print("-" * 40)
    print(f"Kształt X_validate: {X_validate.shape}")
    print(f"Kształt y_validate: {y_validate.shape}")
    print(f"Kształt X_test: {X_test.shape}")
    print(f"Kształt y_test: {y_test.shape}")
    
   # 6. Zapisywanie danych do plików
    
    OUTPUT_DIR = 'processed_data'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n--- Zapisywanie danych do katalogu: {OUTPUT_DIR} ---")

    # Zapisywanie macierzy X i Y (NumPy)
    np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(OUTPUT_DIR, 'X_validate.npy'), X_validate)
    np.save(os.path.join(OUTPUT_DIR, 'y_validate.npy'), y_validate)
    np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'), y_test)
    
    # Zapisywanie słownika (Pickle)
    with open(os.path.join(OUTPUT_DIR, 'vocab_to_id.pkl'), 'wb') as f:
        pickle.dump(vocab_to_id, f)
    with open(os.path.join(OUTPUT_DIR, 'id_to_vocab.pkl'), 'wb') as f:
        pickle.dump(id_to_vocab, f)
        
    print(f"✅ Dane treningowe i słowniki zapisane w katalogu '{OUTPUT_DIR}'.")

if __name__ == "__main__":
    main()