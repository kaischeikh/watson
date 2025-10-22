from __future__ import annotations
import os, json
from typing import List, Dict, Any, Iterable, Optional
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()

# Common message shape
class Msg(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str

# -------- OpenAI backend --------
class OpenAIBackend:
    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def chat(self, messages: List[Msg], temperature: float = 0.2) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[m.model_dump() for m in messages]
        )
        return resp.choices[0].message.content or ""

# -------- Ollama backend --------
class OllamaBackend:
    def __init__(self, model: str = "llama3.1:8b", url: str = "http://localhost:11434"):
        import httpx
        self.model = model
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=60)

    def chat(self, messages: List[Msg], temperature: float = 0.2) -> str:
        # Ollama chat endpoint (streams by default; here we ask for non streaming)
        payload = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "options": {"temperature": temperature},
            "stream": False,
        }
        r = self.http.post(f"{self.url}/api/chat", json=payload)
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("content", "")