"""`uv run tinsel-sheets`: start the backend and give Google Sheets an https address for it."""

from __future__ import annotations

import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

import httpx

from tinsel_grid.llm import ROOT

CODE_GS = ROOT / "google_sheets" / "Code.gs"
PORT = 8780
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _wait_for_backend(proc: subprocess.Popen, timeout_s: float = 60.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            sys.exit("The backend stopped during startup; see the error above.")
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/api/status", timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.3)
    proc.terminate()
    sys.exit("The backend did not start within a minute.")


def _stop(*_: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    cf = shutil.which("cloudflared") or shutil.which("cloudflared", path="/opt/homebrew/bin:/usr/local/bin")
    if not cf:
        sys.exit("Install cloudflared first: `brew install cloudflared` (or see developers.cloudflare.com)")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            sys.exit(f"Port {PORT} is already in use. Stop the other tinsel-app / tinsel-sheets first.")

    # Closing the terminal must also close the public address.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop)

    env = {**os.environ, "TINSEL_PREWARM": "1"}
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tinsel_grid.server:app", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT),
        env=env,
    )
    tun = None
    try:
        _wait_for_backend(srv)
        tun = subprocess.Popen(
            [cf, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert tun.stdout is not None
        shown = False
        for line in tun.stdout:  # keep reading, or the tunnel blocks on a full pipe
            m = URL_RE.search(line)
            if m and not shown and "api.trycloudflare.com" not in line:
                shown = True
                if CODE_GS.exists():
                    pattern = r'const DEFAULT_BACKEND_URL = "[^"]*";'
                    CODE_GS.write_text(re.sub(pattern, f'const DEFAULT_BACKEND_URL = "{m.group(0)}";', CODE_GS.read_text()))
                print(f"\n🎄 Backend URL: {m.group(0)}")
                print("   First time: paste google_sheets/Code.gs, it already contains this address.")
                print("   Already set up: Tinsel → Set backend URL in your sheet.")
                print("   Keep this terminal open. Anyone with the address can use your keys while it runs.\n", flush=True)
            elif " ERR " in line:
                print(line, end="", flush=True)
        tun.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (tun, srv):
            if proc is not None:
                proc.terminate()


if __name__ == "__main__":
    main()
