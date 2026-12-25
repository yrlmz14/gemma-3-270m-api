FROM ghcr.io/ggml-org/llama.cpp:server

# Bake Gemma 3 270M Instruct Q4_K_M (~250 MB) into the image for fast cold starts
ARG MODEL_URL="https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_K_M.gguf"
ADD ${MODEL_URL} /models/model.gguf

ENV PORT=8080
ENV N_CTX=4096

ENTRYPOINT []
CMD ["sh", "-c", "exec /app/llama-server -m /models/model.gguf --host 0.0.0.0 --port ${PORT:-8080} -c ${N_CTX:-4096}"]
