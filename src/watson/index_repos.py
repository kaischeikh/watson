from __future__ import annotations
import argparse, glob, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable, List, Dict, Any, Tuple

from langchain_community.vectorstores import FAISS, Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain.docstore.document import Document
from tqdm import tqdm

# ------------ config defaults ------------
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # local, good quality/speed
EXTS = {".py",".ipynb",".md",".rst",".txt",".yaml",".yml",".json",".toml",".ini",
        ".sh",".bash",".zsh",".js",".ts",".jsx",".tsx",".java",".kt",".scala",".go",
        ".rs",".cpp",".c",".h",".cs",".php",".rb",".swift",".m",".mm",".sql"}
DEFAULT_DB = "faiss"  # 'faiss' | 'chroma'
OUT_DIR = Path("code_index_lc")
# -----------------------------------------

def iter_paths(specs: List[str]) -> Iterable[Path]:
    for spec in specs:
        for p in glob.glob(spec, recursive=True):
            pth = Path(p).expanduser().resolve()
            if pth.is_dir():
                yield from pth.rglob("*")
            else:
                yield pth

def lang_for_suffix(suffix: str):
    return {
        ".py": Language.PYTHON, ".js": Language.JS, ".ts": Language.TS,
        ".java": Language.JAVA, ".go": Language.GO, ".rs": Language.RUST,
        ".cpp": Language.CPP, ".c": Language.C, ".rb": Language.RUBY,
    }.get(suffix)

def line_aware_chunks(text: str, chunk_size=800, chunk_overlap=120) -> List[Tuple[int,int,str]]:
    """Split by lines while preserving line numbers."""
    lines = text.splitlines()
    chunks = []
    i = 0
    while i < len(lines):
        j = min(len(lines), i + chunk_size)
        chunk = "\n".join(lines[i:j])
        chunks.append((i+1, j, chunk))  # 1-based
        i = j - chunk_overlap
        if i < 0: i = 0
    return chunks

def split_text(text: str, path: Path, code_chunk=900, code_overlap=150, doc_chunk=1200, doc_overlap=200):
    # Prefer language-aware splitter for code; fall back to line-aware
    lang = lang_for_suffix(path.suffix)
    if lang:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang, chunk_size=code_chunk, chunk_overlap=code_overlap
        )
        spans = splitter.split_text(text)
        # We still want line numbers => map back roughly by greedy scan
        # (fast approximation; for exact lines, use line_aware_chunks for all)
        return [(1, 1, s) for s in spans]  # start/end unknown; we’ll recompute below
    else:
        return line_aware_chunks(text, chunk_size=doc_chunk, chunk_overlap=doc_overlap)

def recompute_lines_from_content(full_text: str, chunk_texts: List[str]) -> List[Tuple[int,int,str]]:
    # If we used LC splitter (no line info), recover coarse line ranges via streaming search
    lines = full_text.splitlines()
    out = []
    cursor = 0
    for c in chunk_texts:
        clines = c.splitlines()
        # naive rolling match
        found = None
        for start in range(cursor, len(lines)):
            if lines[start:start+len(clines)] == clines:
                found = (start+1, start+len(clines))
                cursor = start + len(clines) - 50  # small overlap backoff
                if cursor < 0: cursor = 0
                break
        if not found:
            # fallback: approximate
            found = (1, 1)
        out.append((found[0], found[1], c))
    return out

def read_file_safe(p: Path) -> str | None:
    try:
        if p.suffix.lower() not in EXTS or not p.is_file():
            return None
        # skip obviously large binaries
        if p.stat().st_size > 2_000_000:
            return None
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None

def load_docs(paths: List[Path], max_workers: int = 8,
              code_chunk=900, code_overlap=150, doc_chunk=1200, doc_overlap=200) -> List[Document]:
    docs: List[Document] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(read_file_safe, p): p for p in paths}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Reading files"):
            p = futs[fut]
            text = fut.result()
            if not text: continue
            spans = split_text(text, p, code_chunk, code_overlap, doc_chunk, doc_overlap)
            if spans and spans[0][0] == 1 and spans[0][1] == 1 and len(spans[0][2]) > 0:
                # we used LC splitter; recover line ranges:
                chunk_texts = [s[2] for s in spans]
                spans = recompute_lines_from_content(text, chunk_texts)
            for idx, (start, end, chunk) in enumerate(spans):
                docs.append(Document(
                    page_content=chunk,
                    metadata={"path": str(p), "relpath": p.name, "start": int(start), "end": int(end), "chunk": idx}
                ))
    return docs

def build_store(docs: List[Document], model_name: str, db_kind: str, out_dir: Path,
                use_openai: bool = False, openai_dims: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if use_openai:
        # text-embedding-3-small (1536d) or -large (3072d)
        emb = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=openai_dims or 1536)
    else:
        emb = HuggingFaceEmbeddings(model_name=model_name, encode_kwargs={"normalize_embeddings": True})

    if db_kind == "faiss":
        vs = FAISS.from_documents(docs, emb)
        vs.save_local(str(out_dir / "faiss_lc"))
    elif db_kind == "chroma":
        vs = Chroma.from_documents(docs, emb, persist_directory=str(out_dir / "chroma_lc"))
        vs.persist()
    else:
        raise SystemExit("Unsupported DB kind. Use faiss|chroma.")

def main():
    ap = argparse.ArgumentParser(description="LangChain indexer over code/document files (line-aware)")
    ap.add_argument("--sources", nargs="+", required=True, help="globs/dirs/repos to index")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--db", choices=["faiss","chroma"], default=DEFAULT_DB)
    ap.add_argument("--hf-model", default=DEFAULT_MODEL, help="HF model when not using OpenAI embeddings")
    ap.add_argument("--openai-emb", action="store_true", help="Use OpenAI embeddings instead of HF")
    ap.add_argument("--openai-dims", type=int, default=None, help="OpenAI embedding dims (1536 or 3072)")
    ap.add_argument("--workers", type=int, default=8, help="I/O concurrency for reading files")
    ap.add_argument("--code-chunk", type=int, default=900)
    ap.add_argument("--code-overlap", type=int, default=150)
    ap.add_argument("--doc-chunk", type=int, default=1200)
    ap.add_argument("--doc-overlap", type=int, default=200)
    args = ap.parse_args()

    paths = [p for p in iter_paths(args.sources)]
    docs = load_docs(paths, max_workers=args.workers,
                     code_chunk=args.code_chunk, code_overlap=args.code_overlap,
                     doc_chunk=args.doc_chunk, doc_overlap=args.doc_overlap)
    if not docs:
        print("No indexable documents found.")
        return

    print(f"Indexing {len(docs)} chunks to {args.db.upper()} in {args.out} ...")
    build_store(docs, args.hf_model, args.db, Path(args.out),
                use_openai=args.openai_emb, openai_dims=args.openai_dims)
    print("✅ Done.")

if __name__ == "__main__":
    main()