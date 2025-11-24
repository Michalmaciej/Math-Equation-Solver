from typing import List, Dict, Tuple

# Lista relacji przestrzennych, które ignorujemy w pierwszej fazie
RELATION_TOKENS = {
    'Right', 'Left', 'Above', 'Below', 'NoRel', 'Subscript', 'Superscript', 
    'Fraction', 'Under', 'Over', 'sqrt', 'cdot', 'sum', 'int', 'prod', 'lim',
    # UWAGA: 'sqrt', 'sum' itd. są często traktowane jako symbole, ale 
    # w uproszczonym parsowaniu REL je usuwamy. Później przyda się reguła konwersji REL -> LaTeX.
}

# --- FUNKCJA 1: Parsowanie Surowych Etykiet CROHME ---

def parse_crohme_labels(labels_file_path: str) -> Dict[str, List[str]]:
    """
    Parsuje plik etykiet CROHME, filtrując tokeny relacji i zwracając listę tokenów formuły.

    Zwraca słownik: {względna_ścieżka_inkml: [token1, token2, token3, ...]}
    """
    labels_map = {}
    try:
        with open(labels_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                    
                inkml_path = parts[0]
                
                # Formuła to wszystkie tokeny po pierwszej ścieżce
                # Filtracja tokenów relacji przestrzennych
                formula_tokens = [
                    token.strip() for token in parts[1:] 
                    if token not in RELATION_TOKENS and token.strip()
                ]
                
                # Tokeny są oddzielnymi elementami, np. ['4', 'n', '-', '4']
                labels_map[inkml_path] = formula_tokens
                
    except FileNotFoundError:
        print(f"Brak pliku etykiet: {labels_file_path}")
        return {}
        
    return labels_map

# --- FUNKCJA 2: Budowa Słownika Tokenów ---

def build_vocabulary(token_lists: List[List[str]]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Tworzy mapowanie token -> ID i ID -> token na podstawie wszystkich formuł.
    Dodaje tokeny specjalne: <PAD>, <SOS>, <EOS>.
    """
    
    # Zdefiniuj tokeny specjalne i ich ID
    SPECIAL_TOKENS = ['<PAD>', '<SOS>', '<EOS>']
    
    # 1. Zbieranie wszystkich unikalnych tokenów
    all_tokens = set()
    for tokens in token_lists:
        all_tokens.update(tokens)
        
    # 2. Tworzenie mapowania: Token -> ID
    vocab_to_id = {}
    
    # Dodaj tokeny specjalne jako pierwsze (mają niskie ID)
    for i, token in enumerate(SPECIAL_TOKENS):
        vocab_to_id[token] = i
        
    # Dodaj tokeny formuł
    current_id = len(SPECIAL_TOKENS)
    for token in sorted(list(all_tokens)):
        vocab_to_id[token] = current_id
        current_id += 1
        
    # 3. Tworzenie mapowania odwrotnego: ID -> Token
    id_to_vocab = {id: token for token, id in vocab_to_id.items()}
    
    print(f"Utworzono słownik o rozmiarze: {len(vocab_to_id)}")
    
    return vocab_to_id, id_to_vocab

# --- FUNKCJA 3: Tokenizacja i Padding (Wypełnienie) ---

def tokenize_and_pad(formula_tokens: List[str], vocab_to_id: Dict[str, int], max_len: int) -> List[int]:
    """
    Konwertuje sekwencję tokenów na ID, dodaje znaczniki <SOS> i <EOS> oraz wypełnienie <PAD>.
    """
    # 1. Dodawanie znaczników <SOS> i <EOS>
    sequence = ['<SOS>'] + formula_tokens + ['<EOS>']
    
    # 2. Konwersja na ID
    token_ids = [vocab_to_id.get(token, vocab_to_id['<PAD>']) for token in sequence]
    
    # Upewnij się, że nie przekraczasz maksymalnej długości (zostaw miejsce na PAD)
    token_ids = token_ids[:max_len]
    
    # 3. Wypełnianie (Padding)
    pad_id = vocab_to_id['<PAD>']
    padding_needed = max_len - len(token_ids)
    
    if padding_needed > 0:
        token_ids.extend([pad_id] * padding_needed)
        
    return token_ids

