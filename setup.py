#!/usr/bin/env python3
"""
Cross-platform, one-shot setup + launcher for the OCR Eval Harness.

Works identically on Windows, macOS, and Linux. It:
  1. creates a local virtual environment in ./.venv
  2. installs dependencies from requirements.txt into it
  3. (unless --setup-only) launches the app and opens your browser

Usage:
  python setup.py              # set up if needed, then run
  python setup.py --setup-only # just install, don't launch
  python setup.py --run        # skip install, just run (assumes already set up)
"""

import os
import sys
import subprocess
import venv
import platform

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")


def venv_python():
    if platform.system() == "Windows":
        return os.path.join(VENV, "Scripts", "python.exe")
    return os.path.join(VENV, "bin", "python")


def ensure_venv():
    py = venv_python()
    if not os.path.exists(py):
        print("[setup] creating virtual environment in .venv …")
        venv.EnvBuilder(with_pip=True).create(VENV)
    return py


def install(py):
    print("[setup] installing dependencies …")
    subprocess.check_call([py, "-m", "pip", "install", "--upgrade", "pip", "-q"])
    subprocess.check_call([py, "-m", "pip", "install", "-q", "-r",
                           os.path.join(ROOT, "requirements.txt")])
    print("[setup] dependencies ready.")


def run(py):
    url = "http://127.0.0.1:5050"
    print(f"\n[run] starting server at {url}  (Ctrl+C to stop)\n")
    try:
        import webbrowser, threading
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    except Exception:
        pass
    subprocess.call([py, os.path.join(ROOT, "app.py")])


def main():
    args = sys.argv[1:]
    py = ensure_venv()
    if "--run" not in args:
        install(py)
    if "--setup-only" in args:
        print("\n[done] Setup complete. Launch later with:  python setup.py --run")
        return
    run(py)


if __name__ == "__main__":
    main()
