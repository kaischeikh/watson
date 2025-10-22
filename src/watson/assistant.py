from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from . import tools
from .backends import Msg, OpenAIBackend, OllamaBackend
from .prompt import SYSTEM_PROMPT

def choose_backend(kind: str, model: str):
    if kind == "openai":
        return OpenAIBackend(model=model)
    elif kind == "ollama":
        return OllamaBackend(model=model)
    raise SystemExit("Unknown backend. Use 'openai' or 'ollama'.")

def attempt_tool_call(text: str) -> Dict[str, Any] | None:
    """
    If the assistant output is a pure JSON object with keys 'tool' and 'args',
    parse and run it. Otherwise return None.
    """
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None
    try:
        data = json.loads(text)
        tool = data.get("tool")
        args = data.get("args", {})
        if tool not in {"read_file", "write_file", "run_python", "list_dir"}:
            return {"error": f"Unknown tool '{tool}'."}
        fn = getattr(tools, tool)
        result = fn(**args)
        return {"tool_result": result, "tool": tool}
    except Exception as e:
        return {"error": str(e)}

def repl(backend, system_prompt: str):
    history: List[Msg] = [Msg(role="system", content=system_prompt)]
    print("💬 Code Assistant — type 'exit' to quit.")
    while True:
        user = input("\nYou > ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        history.append(Msg(role="user", content=user))

        # 1st turn: ask model
        out = backend.chat(history)
        print("\nAssistant >", out)

        # If it proposed a tool call as a pure JSON object, execute it once and return result
        maybe = attempt_tool_call(out)
        if maybe:
            print("🔧 Tool >", json.dumps(maybe, indent=2))
            # Append tool result to history and ask model to summarize/continue
            history.append(Msg(role="assistant", content=out))
            history.append(Msg(role="user", content=f"Tool result:\n```json\n{json.dumps(maybe)}\n```"))
            follow = backend.chat(history)
            print("\nAssistant >", follow)
            history.append(Msg(role="assistant", content=follow))
        else:
            history.append(Msg(role="assistant", content=out))

def main():
    ap = argparse.ArgumentParser(description="Lightweight Python Code Assistant")
    ap.add_argument("--backend", choices=["openai", "ollama"], default="ollama")
    ap.add_argument("--model", default=None, help="Model name (e.g., gpt-4o-mini or llama3.1:8b)")
    ap.add_argument("--no-safe", action="store_true", help="(Not recommended) disable safety prompt tightening")
    args = ap.parse_args()

    model = args.model or ("gpt-4o-mini" if args.backend == "openai" else "llama3.1:8b")
    backend = choose_backend(args.backend, model)

    system = SYSTEM_PROMPT
    if not args.no_safe:
        system += "\nNEVER fabricate tool results; only call tools with valid JSON."

    repl(backend, system)

if __name__ == "__main__":
    main()
