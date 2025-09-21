qwen-coder: CLI agent for Ollama (qwen3-coder)
================================================

A minimal interactive CLI that talks to a local Ollama server using the `qwen3-coder` model.

Prerequisites
- Ollama installed locally and running (`ollama serve`) on `http://localhost:11434` (or set `OLLAMA_HOST`).
- Pull the model once: `ollama pull qwen3-coder`.

Install (editable)
- From the project root: `pip install -e .`

Usage
- Interactive chat:
  - `qwen-coder`
  - Options: `--host http://localhost:11434`, `-m qwen3-coder`, `--system "You are a helpful coding agent."`, `--non-stream`, `--temperature 0.2`

- One-shot prompt:
  - `qwen-coder "Write a Python function to add two numbers"`

Environment
- `OLLAMA_HOST` can override the base URL (default `http://localhost:11434`).

Notes
- Streaming is enabled by default; use `--non-stream` to disable.
- Errors are reported if the Ollama server is unreachable or returns non-200.

API Server (FastAPI)
- Start server:
  - `qwen-coder-api`
  - Env vars: `QWEN_CODER_API_HOST=0.0.0.0 QWEN_CODER_API_PORT=8000`
- Health check:
  - `curl http://localhost:8000/health`
- Non-stream chat:
  - `curl -X POST http://localhost:8000/chat -H 'content-type: application/json' -d '{"prompt":"Hello from API"}'`
- Streaming (SSE):
  - `curl -N -X POST http://localhost:8000/chat/stream -H 'content-type: application/json' -d '{"prompt":"Stream please"}'`

Request body
- Either `prompt` or `messages` is required.
- Optional fields: `model` (default `qwen3-coder`), `system`, `options` (passed to Ollama), `host` (override `OLLAMA_HOST`).

CORS
- Enabled for all origins by default (set `QWEN_CODER_CORS_ALL=0` to disable wildcard).

Docker
- Build image:
  - `docker build -t qwen-coder:latest .`
- Run API (connects to host Ollama at `http://host.docker.internal:11434` by default):
  - `docker run --rm -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 qwen-coder:latest`
- Test:
  - `curl http://localhost:8000/health`
  - `curl -X POST http://localhost:8000/chat -H 'content-type: application/json' -d '{"prompt":"Hello from Docker"}'`

Notes for Linux hosts
- If `host.docker.internal` is not available, use your LAN IP or `--network host` and set `OLLAMA_HOST=http://localhost:11434`.
