"""Small source-grounded retrieval assistant with optional local Ollama generation."""

import os
from pathlib import Path
import re

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"


def _load_passages():
    passages = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = paragraph.strip()
            if len(paragraph) >= 50:
                passages.append({"source": path.name, "text": paragraph})
    return passages


def answer_question(question: str) -> dict:
    """Retrieve relevant project notes and optionally ask a local Ollama model."""
    passages = _load_passages()
    if not passages:
        return {
            "mode": "unavailable",
            "answer": "No knowledge-base documents were found.",
            "sources": [],
        }

    documents = [item["text"] for item in passages]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(documents + [question])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    best_indices = similarities.argsort()[::-1][:3]
    selected = [passages[index] | {"score": float(similarities[index])} for index in best_indices]
    selected = [item for item in selected if item["score"] > 0.01]

    if not selected:
        return {
            "mode": "retrieval_only",
            "answer": (
                "I could not find a sufficiently relevant note in the project knowledge base. "
                "Try asking about the dataset, sensors, validation, anomaly detection or model limitations."
            ),
            "sources": [],
        }

    context = "\n\n".join(
        f"[{item['source']}] {item['text']}" for item in selected
    )
    model_name = os.getenv("OLLAMA_MODEL", "").strip()
    if model_name:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        prompt = (
            "Answer using only the supplied context. If the context does not support an answer, "
            "say so. Cite source filenames in square brackets. Do not provide live operating "
            "instructions or claim to diagnose a real turbine.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"
        )
        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={"model": model_name, "prompt": prompt, "stream": False},
                timeout=45,
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()
            if answer:
                return {
                    "mode": "local_ollama_rag",
                    "answer": answer,
                    "sources": [
                        {"file": item["source"], "relevance": round(item["score"], 3)}
                        for item in selected
                    ],
                }
        except requests.RequestException:
            pass

    excerpts = "\n\n".join(
        f"**{item['source']}**\n{item['text']}" for item in selected
    )
    return {
        "mode": "retrieval_only",
        "answer": (
            "I found these relevant project notes. This mode retrieves source passages; "
            "it does not generate a new LLM answer.\n\n" + excerpts
        ),
        "sources": [
            {"file": item["source"], "relevance": round(item["score"], 3)}
            for item in selected
        ],
    }
