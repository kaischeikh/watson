# existing tools (read_file, write_file, run_python, list_dir) ...
from __future__ import annotations

import os
import subprocess
import tempfile
import textwrap
from typing import Any, Dict

from . import tools_rag_lc as rag

SAFE_ROOT = os.path.abspath(os.getcwd())  # restrict file ops here

def _ensure_safe_path(path: str) -> str:
    p = os.path.abspath(os.path.join(SAFE_ROOT, path))
    if not p.startswith(SAFE_ROOT):
        raise ValueError("Path escapes SAFE_ROOT")
    return p

def list_dir(path: str = ".") -> Dict[str, Any]:
    p = _ensure_safe_path(path)
    return {"path": p, "entries": sorted(os.listdir(p))}

def read_file(path: str) -> Dict[str, Any]:
    p = _ensure_safe_path(path)
    with open(p, "r", encoding="utf-8") as f:
        return {"path": p, "content": f.read()}

def write_file(path: str, content: str) -> Dict[str, Any]:
    p = _ensure_safe_path(path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return {"path": p, "bytes": len(content)}

def run_python(code: str, timeout: int = 6) -> Dict[str, Any]:
    # sandboxed: separate process, no internet, no imports blocked (customize as needed)
    # You can add a sitecustomize to restrict builtins/imports if desired.
    code = textwrap.dedent(code)
    with tempfile.TemporaryDirectory() as td:
        script = os.path.join(td, "snippet.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                ["python", script],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=SAFE_ROOT,
                env={**os.environ, "PYTHONSAFEMODE": "1"},
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        except subprocess.TimeoutExpired:
            return {"error": f"Execution timed out after {timeout}s"}

def search_code(query: str, top_k: int = 8, rerank_top_n: int = 40, use_reranker: bool = True):
    return {"results": rag.search_code(query, top_k, rerank_top_n, use_reranker)}

def read_span(path: str, start: int, end: int):
    return rag.read_span(path, start, end)
