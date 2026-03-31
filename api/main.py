from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from model.predictor import MuongPredictor

app = FastAPI(title="AI Language Muong")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = MuongPredictor()


@app.on_event("startup")
def startup():
    predictor.load()


class ChatRequest(BaseModel):
    user_id: int = 1
    text: str
    region_hint: str | None = None


class DetectRequest(BaseModel):
    sentence: str


@app.get("/")
def root():
    return {
        "success": True,
        "status": "ok",
        "message": "AI Language Muong API"
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    reply = predictor.predict(req.text)
    terms = predictor.detect(req.text)

    return {
        "success": True,
        "data": {
            "reply": reply,
            "matched_terms": [
                {
                    "local_term": t["word"],
                    "standard_vi": t["meaning"]
                }
                for t in terms
            ]
        },
        "message": "Chat success"
    }


@app.post("/api/detect")
def detect(req: DetectRequest):
    found = predictor.detect(req.sentence)

    return {
        "success": True,
        "data": {
            "sentence": req.sentence,
            "count": len(found),
            "words": found
        },
        "message": "Detect success"
    }


@app.get("/api/dictionary")
def dictionary():
    words = [
        {
            "muong": k,
            "vietnamese": v["vietnamese"],
            "category": v["category"]
        }
        for k, v in predictor.muong_to_vi.items()
    ]

    return {
        "success": True,
        "data": {
            "total": len(words),
            "words": words
        },
        "message": "Dictionary success"
    }