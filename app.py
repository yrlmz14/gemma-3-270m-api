"""Zero-dependency bootstrapper for Gemma 3 270M Instruct (GGUF Q4_K_M) via llama-server.

Designed for Cloud Run Starter Tier (--no-build, python313):
downloads the prebuilt Linux x64 CPU llama-server binary and model weights
into /tmp on cold start, then execs directly into llama-server.
"""

import os
import stat
import sys
import tarfile
import urllib.request
from pathlib import Path

MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_K_M.gguf",
)
LLAMA_URL = os.environ.get(
    "LLAMA_URL",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13710/llama-b13710-bin-ubuntu-x64.tar.gz",
)
PORT = os.environ.get("PORT", "8080")
N_CTX = os.environ.get("N_CTX", "2048")
API_KEY = os.environ.get("API_KEY", "")

WORK_DIR = Path(os.environ.get("WORK_DIR", "/tmp/gemma-api"))
BIN_DIR = WORK_DIR / "bin"
MODEL_PATH = WORK_DIR / "model.gguf"


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "gemma-3-270m-api/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1024 * 1024):
            out.write(chunk)
    tmp.replace(dest)


def ensure_llama_server() -> Path:
    existing = list(BIN_DIR.rglob("llama-server")) if BIN_DIR.exists() else []
    if existing:
        return existing[0]

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    archive = WORK_DIR / "llama.tar.gz"
    download(LLAMA_URL, archive)
    print(f"Extracting {archive} -> {BIN_DIR}", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(BIN_DIR)
    archive.unlink(missing_ok=True)

    found = list(BIN_DIR.rglob("llama-server"))
    if not found:
        sys.exit("ERROR: llama-server binary not found in archive")
    binary = found[0]
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return binary


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    binary = ensure_llama_server()
    if not MODEL_PATH.exists():
        download(MODEL_URL, MODEL_PATH)

    lib_dir = str(binary.parent)
    env = os.environ.copy()
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir

    args = [
        str(binary),
        "-m", str(MODEL_PATH),
        "--host", "0.0.0.0",
        "--port", PORT,
        "-c", N_CTX,
    ]
    if API_KEY:
        args += ["--api-key", API_KEY]

    print(f"Starting llama-server on 0.0.0.0:{PORT} (ctx={N_CTX})", flush=True)
    os.execve(str(binary), args, env)


if __name__ == "__main__":
    main()
