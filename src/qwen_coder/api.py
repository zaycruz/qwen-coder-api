from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from starlette.responses import JSONResponse, StreamingResponse

from .ollama_client import (
    DEFAULT_OLLAMA_HOST,
    OllamaError,
    chat_once,
    chat_stream,
)


# ---------- Models ----------


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = Field(default="qwen3-coder", description="Ollama model name")
    messages: Optional[List[Message]] = Field(default=None, description="Chat messages")
    prompt: Optional[str] = Field(default=None, description="Convenience single prompt")
    system: Optional[str] = Field(default=None, description="Optional system prompt")
    options: Optional[Dict[str, Any]] = Field(default=None, description="Ollama options map")
    host: Optional[str] = Field(default=None, description="Override Ollama host URL")

    @model_validator(mode="after")
    def check_input(self) -> "ChatRequest":
        if not self.messages and not (self.prompt and self.prompt.strip()):
            raise ValueError("Provide either messages or prompt")
        return self


class ChatResponse(BaseModel):
    # Pass-through primary fields from Ollama
    model: Optional[str] = None
    created_at: Optional[str] = None
    message: Optional[Message] = None
    done: Optional[bool] = None
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None


# ---------- App ----------


app = FastAPI(title="qwen-coder API", version="0.1.0")

# Enable permissive CORS by default for easier app integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if os.environ.get("QWEN_CODER_CORS_ALL", "1") == "1" else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_messages(req: ChatRequest) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    if req.system:
        msgs.append({"role": "system", "content": req.system})
    if req.messages:
        msgs.extend([m.model_dump() for m in req.messages])
    elif req.prompt:
        msgs.append({"role": "user", "content": req.prompt})
    return msgs


def _host(req: ChatRequest) -> str:
    return req.host or os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        result = chat_once(
            model=req.model,
            messages=_build_messages(req),
            base_url=_host(req),
            options=req.options,
        )
        return JSONResponse(result)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


def _sse(events: Iterable[Dict[str, Any]]):
    for ev in events:
        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
def chat_streaming(req: ChatRequest):
    try:
        events = chat_stream(
            model=req.model,
            messages=_build_messages(req),
            base_url=_host(req),
            options=req.options,
        )
        return StreamingResponse(
            _sse(events),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


# Optional: simple index
@app.get("/")
def index() -> Dict[str, Any]:
    return {
        "name": "qwen-coder API",
        "version": "0.1.0",
        "endpoints": [
            {"method": "GET", "path": "/health"},
            {"method": "POST", "path": "/chat"},
            {"method": "POST", "path": "/chat/stream"},
        ],
        "default_model": "qwen3-coder",
        "ollama_host": os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
    }


def main() -> None:
    """Run a development server via `qwen-coder-api`."""
    import uvicorn

    host = os.environ.get("QWEN_CODER_API_HOST", "0.0.0.0")
    port = int(os.environ.get("QWEN_CODER_API_PORT", "8000"))
    uvicorn.run("qwen_coder.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()

