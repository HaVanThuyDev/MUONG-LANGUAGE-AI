import pandas as pd
import pickle
import sys
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.append(str(Path(__file__).parent.parent))

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_PATH = Path(__file__).parent / "muong_model.pkl"

def load_main_dataset():
    csv_path = DATA_DIR / "muong_dataset.csv"
    df = pd.read_csv(csv_path)
    print(f"Loaded muong_dataset.csv: {len(df)} words")
    return df

def load_supplementary_knowledge():
    knowledge_chunks = []

    for csv_file in DATA_DIR.glob("*.csv"):
        if csv_file.name == "muong_dataset.csv":
            continue
        try:
            df = pd.read_csv(csv_file)
            count = 0

            if 'answer' in df.columns:
                for _, row in df.iterrows():
                    text = str(row['answer']).strip()
                    if text and text.lower() != 'nan':
                        knowledge_chunks.append(text)
                        count += 1
            else:
                for _, row in df.iterrows():
                    combined = " ".join(
                        str(v).strip() for v in row.values
                        if str(v).strip() and str(v).lower() != 'nan'
                    )
                    if combined:
                        knowledge_chunks.append(combined)
                        count += 1

            print(f"Loaded {csv_file.name}: {count} knowledge chunks")
        except Exception as e:
            print(f"Error reading {csv_file.name}: {e}")

    return knowledge_chunks

def build_translation_maps(df):
    muong_to_vi = {}
    vi_to_muong = {}
    for _, row in df.iterrows():
        muong_to_vi[row['muong'].lower()] = {
            'vietnamese': row['vietnamese'],
            'category': row['category'],
            'example': row.get('example_sentence', '')
        }
        for word in str(row['vietnamese']).split('/'):
            vi_to_muong[word.strip().lower()] = row['muong']
    return muong_to_vi, vi_to_muong

def generate_qa_pairs(df):
    pairs = []
    for _, row in df.iterrows():
        muong = row['muong']
        viet = row['vietnamese']
        cat = row['category']
        example = row.get('example_sentence', '')

        pairs.append({
            "input": f"What does '{muong}' mean?",
            "output": f"'{muong}' means '{viet}' (category: {cat})." + (f" Example: {example}" if example else "")
        })
        pairs.append({
            "input": f"Translate '{muong}' to Vietnamese",
            "output": f"{muong} = {viet}"
        })
        for vi_word in str(viet).split('/'):
            vi_word_clean = vi_word.strip()
            pairs.append({
                "input": f"How do you say '{vi_word_clean}' in Muong?",
                "output": f"In Muong, '{vi_word_clean}' is called '{muong}'."
            })
        pairs.append({
            "input": f"Explain the word '{muong}'",
            "output": f"'{muong}' belongs to the category '{cat}' and means '{viet}'." + (f" Example: {example}" if example else "")
        })
    return pairs

def split_into_sentences(text: str):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 10]

def train():
    df = load_main_dataset()
    muong_to_vi, vi_to_muong = build_translation_maps(df)
    dict_pairs = generate_qa_pairs(df)
    
    print(f"Generated dictionary pairs: {len(dict_pairs)}")
    
    raw_knowledge = load_supplementary_knowledge()
    print(f"Raw knowledge chunks: {len(raw_knowledge)}")
    
    knowledge_sentences = []
    for chunk in raw_knowledge:
        sentences = split_into_sentences(chunk)
        if sentences:
            knowledge_sentences.extend(sentences)
        else:
            knowledge_sentences.append(chunk)

    print(f"Processed knowledge sentences: {len(knowledge_sentences)}")
    
    inputs = [p['input'] for p in dict_pairs] + knowledge_sentences
    outputs = [p['output'] for p in dict_pairs] + knowledge_sentences

    print(f"Total corpus size: {len(inputs)}")

    vectorizer = TfidfVectorizer(
        analyzer='char_wb',
        ngram_range=(2, 4),
        min_df=1,
        max_features=50000
    )
    matrix = vectorizer.fit_transform(inputs)

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({
            'inputs': inputs,
            'outputs': outputs,
            'vectorizer': vectorizer,
            'matrix': matrix,
            'muong_to_vi': muong_to_vi,
            'vi_to_muong': vi_to_muong,
        }, f)

    print(f"Training successful")
    print(f"Dictionary pairs: {len(dict_pairs)}")
    print(f"Knowledge sentences: {len(knowledge_sentences)}")
    print(f"Total entries: {len(inputs)}")
    print(f"Saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train()