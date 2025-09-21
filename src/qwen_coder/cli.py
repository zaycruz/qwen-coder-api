import argparse
import os
import sys
from typing import Dict, List

from .ollama_client import chat_stream, chat_once, DEFAULT_OLLAMA_HOST, OllamaError


DEFAULT_MODEL = "qwen3-coder"


def _print_stream(events):
    content_parts: List[str] = []
    try:
        for ev in events:
            msg = ev.get("message") or {}
            delta = msg.get("content") or ""
            if delta:
                content_parts.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
        if not content_parts:
            sys.stdout.write("")
    except KeyboardInterrupt:
        pass
    finally:
        print()  # newline after stream
    return "".join(content_parts)


def interactive_chat(model: str, host: str, system: str | None, non_stream: bool, options: Dict | None):
    messages: List[Dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    print(f"Connected to Ollama at {host} using model '{model}'.")
    print("Type your message. Ctrl+C to exit.\n")

    while True:
        try:
            user = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            return 0

        if not user.strip():
            continue

        messages.append({"role": "user", "content": user})

        print("Assistant:", end=" ")

        if non_stream:
            try:
                result = chat_once(model=model, messages=messages, base_url=host, options=options)
            except OllamaError as e:
                print(f"\nError: {e}")
                messages.pop()  # drop last user msg if failed
                continue
            msg = (result.get("message") or {}).get("content") or ""
            print(msg)
            messages.append({"role": "assistant", "content": msg})
        else:
            try:
                events = chat_stream(model=model, messages=messages, base_url=host, options=options)
                content = _print_stream(events)
            except OllamaError as e:
                print(f"\nError: {e}")
                messages.pop()
                continue
            messages.append({"role": "assistant", "content": content})


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with Ollama qwen3-coder agent.")
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt instead of interactive mode")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL, help="Model name (default: qwen3-coder)")
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST), help="Ollama base URL, e.g. http://localhost:11434")
    parser.add_argument("--system", default="You are a helpful coding agent.", help="System prompt to steer behavior")
    parser.add_argument("--non-stream", action="store_true", help="Disable streaming output")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature")

    args = parser.parse_args(argv)

    options = {}
    if args.temperature is not None:
        options["temperature"] = args.temperature
    if not options:
        options = None

    # Non-interactive: single prompt
    if args.prompt:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": " ".join(args.prompt)})
        try:
            if args.non_stream:
                result = chat_once(model=args.model, messages=messages, base_url=args.host, options=options)
                print((result.get("message") or {}).get("content") or "")
            else:
                events = chat_stream(model=args.model, messages=messages, base_url=args.host, options=options)
                _print_stream(events)
        except OllamaError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return 0

    # Interactive
    try:
        return interactive_chat(args.model, args.host, args.system, args.non_stream, options)
    except OllamaError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

