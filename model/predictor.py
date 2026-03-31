import pickle
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

MODEL_PATH = Path(__file__).parent / "muong_model.pkl"


class MuongPredictor:
    def __init__(self):
        self.loaded = False

    def load(self):
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
        self.inputs = data['inputs']
        self.outputs = data['outputs']
        self.vectorizer = data['vectorizer']
        self.matrix = data['matrix']
        self.muong_to_vi = data['muong_to_vi']
        self.vi_to_muong = data['vi_to_muong']
        self.loaded = True
        print("✅ Model loaded")

    def predict(self, query: str) -> str:
        # --- Nguồn 1: TF-IDF search trên toàn bộ pairs (cả dataset + QA) ---
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        best_idx = int(np.argmax(sims))
        tfidf_score = float(sims[best_idx])
        tfidf_answer = self.outputs[best_idx] if tfidf_score >= 0.1 else None

        # --- Nguồn 2: Direct lookup từ điển, tính score bằng tỉ lệ từ khớp ---
        direct_answer, direct_score = self._direct_lookup_scored(query)

        # --- So sánh: lấy nguồn có score cao hơn ---
        if direct_answer and tfidf_answer:
            if direct_score >= tfidf_score:
                return direct_answer
            else:
                return tfidf_answer
        elif direct_answer:
            return direct_answer
        elif tfidf_answer:
            return tfidf_answer
        else:
            return "Chưa có thông tin về câu hỏi này. Hãy thêm vào dataset!"

    def _direct_lookup_scored(self, query: str):
        """
        Tìm từ Mường/Việt trong câu hỏi, trả về (answer, score).
        Score = độ dài từ khớp / độ dài query (từ dài khớp = chính xác hơn).
        """
        q = query.lower()
        best_answer = None
        best_score = 0.0

        for word, info in self.muong_to_vi.items():
            if word in q:
                score = len(word) / len(q)
                if score > best_score:
                    best_score = score
                    best_answer = (
                        f"'{word}' nghĩa là '{info['vietnamese']}' (nhóm: {info['category']})."
                        + (f" Ví dụ: {info['example']}" if info['example'] else "")
                    )

        for vi_word, muong_word in self.vi_to_muong.items():
            if vi_word in q and len(vi_word) > 2:
                score = len(vi_word) / len(q)
                if score > best_score:
                    best_score = score
                    best_answer = f"Trong tiếng Mường, '{vi_word}' gọi là '{muong_word}'."

        return best_answer, best_score

    def detect(self, sentence: str) -> list:
        found = []
        s = sentence.lower()
        for word, info in self.muong_to_vi.items():
            if word in s:
                found.append({
                    'word': word,
                    'meaning': info['vietnamese'],
                    'category': info['category']
                })
        return found