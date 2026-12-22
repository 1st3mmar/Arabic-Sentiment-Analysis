"""One-command launcher:   python run_app.py

Starts the FastAPI backend on a FREE port (8000, or the next free one), waits until it answers, and opens the web page in the browser.
Options:  --port 8010   --no-browser   --models tfidf_logreg,marbert_v2  (load only some models to save RAM)
"""
import argparse
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEEDED = {"fastapi": "fastapi", "uvicorn": "uvicorn", "pydantic": "pydantic", "scikit-learn": "sklearn", "joblib": "joblib", "pandas": "pandas"}


def free_port(start: int) -> int:
    for p in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:         # nothing is listening -> free
                return p
    raise SystemExit(f"No free port between {start} and {start + 19}. Close the other program or use --port.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--models", default="", help="comma-separated model keys to load (default: all that exist)")
    a = ap.parse_args()
    missing = [pip for pip, mod in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        raise SystemExit("Missing libraries: " + ", ".join(missing) + f'\nInstall them with:   "{sys.executable}" -m pip install ' + " ".join(missing))
    port = free_port(a.port)
    if port != a.port:
        print(f"Port {a.port} is busy, using {port} instead.")
    env = dict(os.environ, PORT=str(port))
    if a.models:
        env["ASA_LOAD_MODELS"] = a.models
    url = f"http://127.0.0.1:{port}/"
    print(f"Starting the API ... the page will open at {url}  (Swagger UI: {url}docs).  Stop with Ctrl+C.")

    def opener():
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "health", timeout=2); break
            except Exception:
                time.sleep(1)
        else:
            return
        if not a.no_browser:
            webbrowser.open(url)
    threading.Thread(target=opener, daemon=True).start()
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1", "--port", str(port)], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
