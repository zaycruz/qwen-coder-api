FROM python:3.13-slim

# Install runtime dependencies
RUN pip install --no-cache-dir --upgrade pip

WORKDIR /app

# Copy only project files (excluding via .dockerignore)
COPY pyproject.toml README.md /app/
COPY src /app/src

# Install the package
RUN pip install --no-cache-dir .

# Expose API port
EXPOSE 8000

# Environment defaults
ENV QWEN_CODER_API_HOST=0.0.0.0 \
    QWEN_CODER_API_PORT=8000 \
    OLLAMA_HOST=http://host.docker.internal:11434

# Run FastAPI server
CMD ["qwen-coder-api"]
