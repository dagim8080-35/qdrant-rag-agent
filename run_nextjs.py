"""Run both the FastAPI RAG/Agent backend (:8000) and the Next.js frontend (:3000)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR / "web"


def main() -> int:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        print("Error: npm was not found on PATH.", file=sys.stderr)
        return 1
    if not (WEB_DIR / "node_modules").exists():
        print("Installing Next.js dependencies first...")
        subprocess.run([npm_cmd, "install"], cwd=str(WEB_DIR), check=True)

    api_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    web_env = {**os.environ, "RAG_API_URL": "http://127.0.0.1:8000"}

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(APP_DIR),
        env=api_env,
    )
    web_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(WEB_DIR),
        env=web_env,
    )

    print("FastAPI backend : http://127.0.0.1:8000")
    print("Next.js frontend: http://127.0.0.1:3000")
    print("Press Ctrl+C to stop both servers.")

    try:
        while True:
            if api_proc.poll() is not None:
                return api_proc.returncode or 1
            if web_proc.poll() is not None:
                return web_proc.returncode or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in (web_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (web_proc, api_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
