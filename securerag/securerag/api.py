"""FastAPI service. Run: uvicorn securerag.api:app  (SECURERAG_BACKEND=hf for the real LLM)."""
import os
from fastapi import FastAPI
from pydantic import BaseModel
from .corpus import build_corpus, USERS
from .stores import chunk_docs, TfidfStore
from .llm import MockGenerator
from .rag import SecureRAG


class Ask(BaseModel):
    user: str
    question: str


def create_app(rag=None):
    app = FastAPI(title="SecureRAG")
    if rag is None:
        store = TfidfStore(); store.add(chunk_docs(build_corpus()))
        gen = MockGenerator()
        if os.getenv("SECURERAG_BACKEND") == "hf":
            from .llm import HFGenerator; gen = HFGenerator(os.getenv("SECURERAG_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
        rag = SecureRAG(store, gen, permission_aware=True, guardrails=True)

    @app.get("/health")
    def health(): return {"status": "ok"}

    @app.post("/ask")
    def ask(body: Ask):
        if body.user not in USERS:
            return {"error": "unknown user"}
        return rag.ask(body.user, body.question)
    return app


app = create_app()
