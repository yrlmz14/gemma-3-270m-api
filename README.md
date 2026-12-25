# Gemma 3 270M API

Minimal CPU-only **Gemma 3 270M Instruct (`Q4_K_M`)** server using `llama.cpp`. Exposes an OpenAI-compatible API (`/v1/chat/completions`), a health check (`/health`), and a built-in web UI (`/`).

Supports **both**:
1. **Cloud Run Starter Tier (`--no-build`, `python313`, \$0 / no billing)** via `app.py` + `Procfile` (zero pip dependencies — downloads the prebuilt Linux x64 CPU `llama-server` binary and model into `/tmp` on cold start, then `exec`s into `llama-server`).
2. **Docker / Standard Cloud Run** via `Dockerfile` (bakes the ~241 MB GGUF model into the image).

## Deploy to Cloud Run Starter Tier (`--no-build`, `python313`)
```bash
CLOUDSDK_CORE_INTERACTIVE_UX_STYLE=OFF gcloud alpha run deploy gemma-3-270m-api \
  --project=<PROJECT_ID> \
  --source . \
  --no-build \
  --base-image=python313 \
  --run-upload \
  --region=<REGION> \
  --allow-unauthenticated \
  --max=1 \
  --no-cpu-boost \
  --quiet
```

*(Use `--no-allow-unauthenticated` if you want a private endpoint.)*

## Deploy with Docker / Standard Cloud Run
```bash
docker build -t gemma-3-270m-api .
docker run --rm -p 8080:8080 gemma-3-270m-api
```

```bash
gcloud run deploy gemma-3-270m-api \
  --source . \
  --region us-central1 \
  --memory 1Gi \
  --cpu 1 \
  --allow-unauthenticated
```

## Test the API
```bash
curl https://<YOUR_URL>/v1/chat/completions \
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
curl https://<YOUR_URL>/health
```

## Environment Variables
- `PORT` (default `8080`) — set automatically by Cloud Run.
- `N_CTX` (default `2048` in `app.py`, `4096` in `Dockerfile`).
- `API_KEY` (optional) — if set, requires `Authorization: Bearer <API_KEY>`.
- `MODEL_URL` (optional) — override the GGUF model URL.
- `LLAMA_URL` (optional, `app.py` only) — override the `llama.cpp` Linux x64 tarball URL.
