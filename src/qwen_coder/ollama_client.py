import json
import sys
import time
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse
import http.client


DEFAULT_OLLAMA_HOST = "http://localhost:11434"


class OllamaError(Exception):
    pass


def _http_conn(base_url: str) -> http.client.HTTPConnection | http.client.HTTPSConnection:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported scheme in OLLAMA_HOST: {parsed.scheme}")
    host = parsed.netloc or parsed.path  # support values like localhost:11434
    if parsed.scheme == "http":
        return http.client.HTTPConnection(host, timeout=60)
    return http.client.HTTPSConnection(host, timeout=60)


def chat_stream(
    *,
    model: str,
    messages: List[Dict[str, str]],
    base_url: str = DEFAULT_OLLAMA_HOST,
    options: Optional[Dict] = None,
) -> Iterable[Dict]:
    """
    Stream chat completions from Ollama's /api/chat endpoint as dict events.

    Yields dicts for each JSON line until a final event with `done: true`.
    """
    body = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if options:
        body["options"] = options

    conn = _http_conn(base_url)
    try:
        path = "/api/chat"
        payload = json.dumps(body)
        headers = {"Content-Type": "application/json"}
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            data = resp.read().decode("utf-8", errors="ignore")
            raise OllamaError(f"Ollama HTTP {resp.status}: {data[:500]}")

        # Read line-delimited JSON chunks
        buf = b""
        while True:
            chunk = resp.read(1)
            if not chunk:
                break
            if chunk == b"\n":
                line = buf.decode("utf-8", errors="ignore").strip()
                buf = b""
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                yield event
                if event.get("done"):
                    break
            else:
                buf += chunk
    finally:
        try:
            conn.close()
        except Exception:
            pass


def chat_once(
    *,
    model: str,
    messages: List[Dict[str, str]],
    base_url: str = DEFAULT_OLLAMA_HOST,
    options: Optional[Dict] = None,
) -> Dict:
    """Non-streaming chat call that returns the final response dict."""
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if options:
        body["options"] = options

    conn = _http_conn(base_url)
    try:
        path = "/api/chat"
        payload = json.dumps(body)
        headers = {"Content-Type": "application/json"}
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="ignore")
        if resp.status != 200:
            raise OllamaError(f"Ollama HTTP {resp.status}: {data[:500]}")
        try:
            return json.loads(data)
        except json.JSONDecodeError as e:
            raise OllamaError("Invalid JSON from Ollama") from e
    finally:
        try:
            conn.close()
        except Exception:
            pass

