#!/usr/bin/env python3
"""Local development runner for SyncMP.

Starts the FastAPI backend and Vite React frontend concurrently.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR
FRONTEND_DIR = ROOT_DIR / "frontend"
VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python3"

processes: list[subprocess.Popen] = []


def cleanup(signum=None, frame=None):
    print("\n[SyncMP] Shutting down development servers...")
    for p in processes:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description="Run SyncMP locally on host.")
    parser.add_argument(
        "--with-worker",
        action="store_true",
        help="Also run the native Celery worker (sequential -P solo) alongside API & UI.",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    python_bin = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

    backend_env = os.environ.copy()
    backend_env["PYTHONPATH"] = str(ROOT_DIR)
    backend_env.setdefault("SYNCMP_REDIS_URL", "redis://localhost:6379/0")
    backend_env.setdefault("SYNCMP_CELERY_BROKER_URL", "redis://localhost:6379/0")
    backend_env.setdefault("SYNCMP_CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

    worker_cmd = [
        python_bin,
        "-m",
        "celery",
        "-A",
        "backend.celery_app.celery_app",
        "worker",
        "--loglevel=INFO",
        "--concurrency=1",
        "-P",
        "solo",
    ]
    worker_proc: subprocess.Popen | None = None
    if args.with_worker:
        print("[SyncMP] Starting native Celery worker (Apple Silicon / VideoToolbox enabled) ...")
        worker_proc = subprocess.Popen(
            worker_cmd,
            cwd=str(ROOT_DIR),
            env=backend_env,
        )
        processes.append(worker_proc)

    print("[SyncMP] Starting FastAPI backend on http://127.0.0.1:8000 ...")
    backend_proc = subprocess.Popen(
        [
            python_bin,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--reload",
        ],
        cwd=str(ROOT_DIR),
        env=backend_env,
    )
    processes.append(backend_proc)

    print("[SyncMP] Starting Vite React frontend on http://localhost:5173 ...")
    frontend_proc = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=str(FRONTEND_DIR),
    )
    processes.append(frontend_proc)

    mode_label = "SyncMP Hybrid Mode (Redis in Docker + Native Apple Silicon)" if args.with_worker else "SyncMP Dev Environment"
    print("\n=======================================================")
    print(f"  {mode_label}")
    if args.with_worker:
        print("  • Celery Worker: Native host (--concurrency=1 -P solo)")
        print("  • Redis Broker:  Docker localhost:6379")
    print("  • Frontend UI:   http://localhost:5173")
    print("  • FastAPI API:   http://127.0.0.1:8000")
    print("  • API Docs:      http://127.0.0.1:8000/docs")
    print("  Press Ctrl+C to terminate all services.")
    print("=======================================================\n")

    worker_restart_times: list[float] = []
    max_restarts_per_window = 5
    restart_window_seconds = 300.0

    while True:
        if worker_proc is not None:
            rc = worker_proc.poll()
            if rc is not None:
                now = time.monotonic()
                worker_restart_times = [t for t in worker_restart_times if now - t < restart_window_seconds]
                if rc < 0:
                    reason = f"signal {-rc}"
                else:
                    reason = f"exit code {rc}"
                print(f"\n[SyncMP] WARNING: Celery worker exited unexpectedly ({reason}).", flush=True)
                if len(worker_restart_times) >= max_restarts_per_window:
                    print(
                        f"[SyncMP] ERROR: Celery worker crashed {max_restarts_per_window} times within "
                        f"{int(restart_window_seconds)}s; not restarting automatically.",
                        flush=True,
                    )
                    worker_proc = None
                else:
                    worker_restart_times.append(now)
                    time.sleep(2.0)
                    print("[SyncMP] Restarting native Celery worker ...", flush=True)
                    if worker_proc in processes:
                        processes.remove(worker_proc)
                    worker_proc = subprocess.Popen(
                        worker_cmd,
                        cwd=str(ROOT_DIR),
                        env=backend_env,
                    )
                    processes.append(worker_proc)

        if backend_proc.poll() is not None or frontend_proc.poll() is not None:
            cleanup()
        time.sleep(1.0)


if __name__ == "__main__":
    main()

