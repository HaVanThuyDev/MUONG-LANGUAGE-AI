"""
Backend API tích hợp model Tiếng Mường
Chạy: uvicorn muong_api:app --reload --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from train import MuongLanguageModel, load_dataset, build_dictionary, generate_training_pairs
from pathlib import Path

app = FastAPI(title="AI Language Muong API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load hoặc train model khi khởi động ---
model = MuongLanguageModel()
MODEL_PATH = "muong_model.pkl"
DATASET_PATH = "muong_dataset.csv"

if Path(MODEL_PATH).exists():
    model.load(MODEL_PATH)
else:
    print("🔄 Chưa có model, đang train...")
    df = load_dataset(DATASET_PATH)
    muong_to_vi, vi_to_muong = build_dictionary(df)
    pairs = generate_training_pairs(df)
    model.load_dictionary(muong_to_vi, vi_to_muong)
    model.train(pairs)
    model.save(MODEL_PATH)


# ============================================================
# SCHEMAS
# ============================================================

class ChatRequest(BaseModel):
    user_id: int = 1
    text: str
    region_hint: str | None = None

class DetectRequest(BaseModel):
    sentence: str

class TranslateRequest(BaseModel):
    word: str
    direction: str = "muong_to_vi"  # hoặc "vi_to_muong"


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {"status": "ok", "message": "AI Language Muong API đang chạy"}


@app.post("/api/chat")
def chat(req: ChatRequest):
    """Chatbot hỏi đáp về Tiếng Mường"""
    reply = model.predict(req.text)
    detected = model.detect_muong_words(req.text)
    return {
        "reply": reply,
        "matched_terms": [
            {"local_term": w["word"], "standard_vi": w["meaning"]}
            for w in detected
        ]
    }


@app.post("/api/translate")
def translate(req: TranslateRequest):
    """Dịch một từ cụ thể"""
    word = req.word.lower().strip()
    if req.direction == "muong_to_vi":
        info = model.muong_to_vi.get(word)
        if info:
            return {"found": True, "word": word, "result": info["vietnamese"],
                    "category": info["category"], "example": info["example"]}
        return {"found": False, "word": word, "result": "Không tìm thấy từ này"}
    else:
        muong = model.vi_to_muong.get(word)
        if muong:
            return {"found": True, "word": word, "result": muong}
        return {"found": False, "word": word, "result": "Không tìm thấy từ này"}


@app.post("/api/detect")
def detect(req: DetectRequest):
    """Nhận diện từ Tiếng Mường trong câu"""
    found = model.detect_muong_words(req.sentence)
    return {
        "sentence": req.sentence,
        "count": len(found),
        "words": found
    }


@app.get("/api/dictionary")
def dictionary(category: str | None = None):
    """Lấy toàn bộ từ điển, có thể lọc theo category"""
    result = []
    for muong, info in model.muong_to_vi.items():
        if category and info["category"] != category:
            continue
        result.append({
            "muong": muong,
            "vietnamese": info["vietnamese"],
            "category": info["category"],
            "example": info["example"]
        })
    return {"total": len(result), "words": result}