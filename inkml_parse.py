import xml.etree.ElementTree as ET
import numpy as np
import os
from typing import Dict, List, Tuple

# --- ZALEŻNOŚCI DO TWOJEJ FUNKCJI ---
# Pamiętaj, aby te zmienne i importy były dostępne globalnie w Twoim skrypcie
INKML_NAMESPACE = {'ink': 'http://www.w3.org/2003/InkML'}
# ------------------------------------

# --- TWOJA FUNKCJA PARSUJĄCA INKML ---

def parse_inkml(file_path: str) -> Dict[str, List[Tuple[float, float]]]:
    """
    Parsuje plik InkML, poprawnie obsługuje przestrzeń nazw i konwertuje 
    współrzędne (X Y X Y...) na listę par (x, y), radząc sobie z przecinkami.
    
    Zwraca słownik: {id_pociągnięcia: [(x1, y1), (x2, y2), ...]}
    """
    
    try:
        tree = ET.parse(file_path)
        root = tree.getroot()
    except (ET.ParseError, FileNotFoundError) as e:
        print(f"BŁĄD: Podczas ładowania/parsowania XML w pliku {file_path}: {e}")
        return {}

    strokes_data = {}
    
    # Wyszukiwanie elementów <trace> z użyciem zdefiniowanej przestrzeni nazw
    traces = root.findall('.//ink:trace', namespaces=INKML_NAMESPACE)

    for trace in traces:
        trace_id = trace.get('id')
        
        # Pobieramy tekst (ciąg współrzędnych) i usuwamy białe znaki na końcach
        points_str = trace.text.strip() if trace.text else ""
        points = []

        # Krok naprawczy: Usuwamy wszystkie przecinki (,), zastępując je spacjami, 
        # a następnie dzielimy ciąg po spacjach. To eliminuje błąd '123,'
        raw_coords = points_str.replace(',', ' ').split()

        # Konwersja na float i grupowanie w pary (x, y)
        try:
            # Filtrujemy, by uniknąć pustych ciągów
            coords_float = [float(c) for c in raw_coords if c]
            
            for i in range(0, len(coords_float), 2):
                if i + 1 < len(coords_float):
                    points.append((coords_float[i], coords_float[i+1]))
            
            strokes_data[trace_id] = points
            
        except ValueError as e:
            # Lepsze logowanie błędu
            print(f"BŁĄD KONWERSJI: w śladzie {trace_id}. Błąd: {e}")
            continue

    return strokes_data

# --- FUNKCJA PRZETWARZANIA CECH (Delta X, Delta Y, EoS) ---

def preprocess_strokes_for_ml(strokes_data: Dict[str, List[Tuple[float, float]]]) -> np.ndarray:
    """
    Przekształca surowe dane pociągnięć (x, y) w sekwencję cech (Delta X, Delta Y, EoS) 
    gotową dla modelu ML.
    """
    
    all_points = []
    
    # 1. Łączenie pociągnięć i dodawanie wskaźnika EoS
    # Sortowanie po kluczu jest ważne dla zachowania poprawnej kolejności rysowania
    for stroke_id in sorted(strokes_data.keys(), key=lambda x: int(x)):
        stroke = strokes_data[stroke_id]
        
        for i, (x, y) in enumerate(stroke):
            # EoS (End of Stroke) jest 1.0 dla ostatniego punktu, 0.0 w przeciwnym razie.
            eos = 1.0 if i == len(stroke) - 1 else 0.0
            all_points.append([x, y, eos])

    if not all_points:
        return np.array([]).reshape(0, 3)

    all_points_array = np.array(all_points, dtype=np.float32)
    
    # 2. Obliczanie współrzędnych Delta (Delta X, Delta Y)
    
    # Oblicz różnicę między obecnym a poprzednim punktem dla całej sekwencji
    delta_coords = all_points_array[1:, :2] - all_points_array[:-1, :2]
    
    # Dodanie [0, 0] na początku dla pierwszego punktu w formule (punkt startowy)
    delta_coords = np.concatenate([[np.zeros(2, dtype=np.float32)], delta_coords], axis=0)

    # 3. Złożenie końcowej sekwencji cech (Delta X, Delta Y, EoS)
    final_features = np.hstack([delta_coords, all_points_array[:, 2:]])

    return final_features

