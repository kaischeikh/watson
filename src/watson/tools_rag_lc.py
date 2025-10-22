from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.vectorstores import FAISS, Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings

# Optional cross-encoder reranker (local, high-quality)
from sentence_transformers import CrossEncoder

IDX_DIR = Path("code_index_lc")
DB_KIND = (Path("code_index_lc/chroma_lc").exists() and "chroma") or "faiss"
MODEL = "sentence-transformers/all-MiniLM-L-6-v2"

_vs = None
_reranker = None

def _lazy_vs():
    global _vs
    if _vs: return
    # choose embeddings to match what you used to build the index
    # (if you used OpenAI at index time, use the same here)
    embed = HuggingFaceEmbeddings(model_name=MODEL, encode_kwargs={"normalize_embeddings": True})
    if DB_KIND == "faiss":
        _vs = FAISS.load_local(str(IDX_DIR / "faiss_lc"), embed, allow_dangerous_deserialization=True)
    else:
        _vs = Chroma(persist_directory=str(IDX_DIR / "chroma_lc"), embedding_function=embed)

def _lazy_reranker():
    global _reranker
    if _reranker: return
    # Small, fast reranker that performs well on code/doc passages
    _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def search_code(query: str, top_k: int = 8, rerank_top_n: int = 40, use_reranker: bool = True) -> List[Dict[str,Any]]:
    _lazy_vs()
    docs = _vs.similarity_search(query, k=max(top_k, rerank_top_n))
    if use_reranker:
        _lazy_reranker()
        pairs = [(query, d.page_content) for d in docs]
        scores = _reranker.predict(pairs).tolist()
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:top_k]
        docs = [d for d,_ in ranked]
    results = []
    for d in docs:
        m = d.metadata or {}
        results.append({
            "path": m.get("path"),
            "relpath": m.get("relpath"),
            "start": int(m.get("start", 1)),
            "end": int(m.get("end", 1)),
            "preview": d.page_content[:2000],
        })
    return results

def read_span(path: str, start: int, end: int) -> Dict[str,Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = max(1, start); end = min(len(text), end)
    snippet = "\n".join(text[start-1:end])
    return {"path": str(p), "start": start, "end": end, "snippet": snippet}