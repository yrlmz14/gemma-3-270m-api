"""Starter Tier (--no-build, python313) server for Gemma 3 270M Instruct (GGUF).

Starts listening on $PORT immediately so Cloud Run's startup probe succeeds
and /health exposes live status + diagnostics (useful when Cloud Logging is off).
Stream-extracts only llama-server + shared libs into /tmp to minimize RAM,
runs llama-server on 127.0.0.1:8081, and proxies all requests.
"""

import http.client
import json
import os
import shutil
import stat
import subprocess
import tarfile
import threading
import traceback
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_K_M.gguf",
)
LLAMA_URL = os.environ.get(
    "LLAMA_URL",
    "https://github.com/ggml-org/llama.cpp/releases/download/b13710/llama-b13710-bin-ubuntu-x64.tar.gz",
)
PORT = int(os.environ.get("PORT", "8080"))
INTERNAL_PORT = 8081
N_CTX = os.environ.get("N_CTX", "512")
API_KEY = os.environ.get("API_KEY", "")

WORK_DIR = Path(os.environ.get("WORK_DIR", "/tmp/gemma-api"))
BIN_DIR = WORK_DIR / "bin"
MODEL_PATH = WORK_DIR / "model.gguf"

KEEP_EXACT = {"llama-server"}
state = {
    "stage": "init",
    "ready": False,
    "error": None,
    "bytes_downloaded": 0,
    "total_bytes": 0,
    "extracted_files": [],
    "ram_mb": None,
    "tmp_free_mb": None,
    "logs": deque(maxlen=40),
}
state_lock = threading.Lock()


def update_sys_info() -> None:
    try:
        meminfo = Path("/proc/meminfo").read_text()
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                state["ram_mb"] = round(int(line.split()[1]) / 1024, 1)
                break
    except Exception:
        pass
    try:
        usage = shutil.disk_usage("/tmp")
        state["tmp_free_mb"] = round(usage.free / (1024 * 1024), 1)
    except Exception:
        pass


def log(msg: str) -> None:
    print(msg, flush=True)
    with state_lock:
        state["logs"].append(msg)


def should_extract(name: str) -> bool:
    base = os.path.basename(name)
    if base in KEEP_EXACT:
        return True
    if ".so" in base:
        return True
    return False


def stream_extract_llama() -> Path:
    existing = list(BIN_DIR.rglob("llama-server")) if BIN_DIR.exists() else []
    if existing:
        return existing[0]

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with state_lock:
        state["stage"] = "downloading_llama_server"
    log(f"Stream-extracting {LLAMA_URL}")
    req = urllib.request.Request(LLAMA_URL, headers={"User-Agent": "gemma-3-270m-api/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for member in tar:
                if not (member.isfile() or member.issym()):
                    continue
                if not should_extract(member.name):
                    continue
                dest = BIN_DIR / os.path.basename(member.name)
                if member.issym():
                    if dest.exists() or dest.is_symlink():
                        dest.unlink()
                    os.symlink(os.path.basename(member.linkname), dest)
                else:
                    src = tar.extractfile(member)
                    if src is None:
                        continue
                    with src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out, length=256 * 1024)
                    if os.path.basename(member.name) == "llama-server":
                        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                with state_lock:
                    state["extracted_files"].append(dest.name)
    binary = BIN_DIR / "llama-server"
    if not binary.exists():
        raise RuntimeError("llama-server binary not found in tarball")
    return binary


def download_model() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return
    with state_lock:
        state["stage"] = "downloading_model"
        state["bytes_downloaded"] = 0
        state["total_bytes"] = 0
    tmp = MODEL_PATH.with_suffix(".part")
    log(f"Downloading {MODEL_URL}")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "gemma-3-270m-api/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        with state_lock:
            state["total_bytes"] = total
        done = 0
        while chunk := resp.read(512 * 1024):
            out.write(chunk)
            done += len(chunk)
            with state_lock:
                state["bytes_downloaded"] = done
    tmp.replace(MODEL_PATH)
    log(f"Model saved: {MODEL_PATH.stat().st_size} bytes")


def wait_internal_ready(timeout: float = 120.0) -> bool:
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", INTERNAL_PORT, timeout=2)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def bootstrap() -> None:
    try:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        update_sys_info()
        log(f"Bootstrap start: ram_mb={state['ram_mb']} tmp_free_mb={state['tmp_free_mb']}")

        binary = stream_extract_llama()
        update_sys_info()
        log(f"Extracted {len(state['extracted_files'])} files; ram_mb={state['ram_mb']} tmp_free_mb={state['tmp_free_mb']}")

        download_model()
        update_sys_info()
        log(f"Model ready; ram_mb={state['ram_mb']} tmp_free_mb={state['tmp_free_mb']}")

        env = os.environ.copy()
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{BIN_DIR}:{prev_ld}" if prev_ld else str(BIN_DIR)

        cmd = [
            str(binary),
            "-m", str(MODEL_PATH),
            "--host", "127.0.0.1",
            "--port", str(INTERNAL_PORT),
            "-c", N_CTX,
            "--no-mmap",
        ]
        if API_KEY:
            cmd += ["--api-key", API_KEY]

        with state_lock:
            state["stage"] = "starting_llama_server"
        log(f"Launching: {' '.join(cmd)}")

        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def pump_logs() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                log(f"[llama] {line.rstrip()}")
            code = proc.wait()
            with state_lock:
                state["ready"] = False
                if state["stage"] != "error":
                    state["stage"] = "exited"
                    state["error"] = f"llama-server exited with code {code}"
            log(f"llama-server exited with code {code}")

        threading.Thread(target=pump_logs, daemon=True).start()

        if wait_internal_ready(120):
            update_sys_info()
            with state_lock:
                state["stage"] = "ready"
                state["ready"] = True
            log(f"READY! ram_mb={state['ram_mb']}")
        else:
            with state_lock:
                if not state["error"]:
                    state["stage"] = "error"
                    state["error"] = "Timed out waiting for llama-server /health"
    except Exception as exc:
        tb = traceback.format_exc()
        update_sys_info()
        with state_lock:
            state["stage"] = "error"
            state["error"] = f"{type(exc).__name__}: {exc}\n{tb}"
        log(f"BOOTSTRAP ERROR: {exc}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _proxy(self) -> None:
        with state_lock:
            ready = state["ready"]
            stage = state["stage"]
            err = state["error"]
        if self.path == "/health" or (self.path == "/" and not ready):
            update_sys_info()
            with state_lock:
                snapshot = {
                    k: (list(v) if isinstance(v, deque) else v)
                    for k, v in state.items()
                }
            self._send_json(200 if ready else (500 if err else 503), snapshot)
            return
        if not ready:
            self._send_json(503, {"status": stage, "error": err})
            return

        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {
            k: v for k, v in self.headers.items()
            if k.lower() not in {"host", "connection", "transfer-encoding"}
        }
        try:
            conn = http.client.HTTPConnection("127.0.0.1", INTERNAL_PORT, timeout=180)
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in {"transfer-encoding", "connection", "content-length"}:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            conn.close()
        except Exception as exc:
            self._send_json(502, {"error": f"proxy error: {exc}"})

    do_GET = _proxy
    do_POST = _proxy
    do_OPTIONS = _proxy
    do_HEAD = _proxy


def main() -> None:
    threading.Thread(target=bootstrap, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    log(f"Listening on 0.0.0.0:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
