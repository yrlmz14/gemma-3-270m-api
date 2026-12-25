# Gemma 3 270M API

Minimal CPU-only **Gemma 3 270M Instruct (`Q4_K_M`)** server using the official `llama.cpp` server image. Exposes an OpenAI-compatible API (`/v1/chat/completions`), a health check (`/health`), and a built-in web UI (`/`).

## Files
- [Dockerfile](./Dockerfile) — downloads and bakes `google_gemma-3-270m-it-Q4_K_M.gguf` (~250 MB) directly into `ghcr.io/ggml-org/llama.cpp:server` for fast cold starts.

## Run Locally (Docker)
```bash
docker build -t gemma-3-270m-api .
docker run --rm -p 8080:8080 gemma-3-270m-api
```

## Deploy to Google Cloud Run
```bash
gcloud run deploy gemma-3-270m-api \
  --source . \
  --region us-central1 \
  --memory 1Gi \
  --cpu 1 \
  --allow-unauthenticated
```

> **Tip:** To protect a public endpoint with a bearer token, set `API_KEY` or append `--api-key "$API_KEY"` to the `CMD` in `Dockerfile` (Cloud Run secret or env var).

## Test the API
Replace `http://localhost:8080` with your deployed `*.cloud.run` / `*.run.app` URL:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3-270m-it",
    "messages": [
      {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 128
  }'
```

Health check:
```bash
curl http://localhost:8080/health
```

## Configuration
- `PORT` (default `8080`) — Cloud Run sets this automatically.
- `N_CTX` (default `4096`) — context window size (increase up to `32768` with more RAM).
- `MODEL_URL` (build arg) — override to bake a different GGUF quant (e.g. `Q5_K_M` or `Q8_0`).
