"""
Aj UI Launcher

Starts both the FastAPI Backend and Next.js Frontend simultaneously.
Shuts them both down cleanly when you press Ctrl+C.

ASYNC FIXES:
  - time.sleep(2) after launching servers → async port-polling loop (wait_for_port)
  - time.sleep(1) in keep-alive loop → asyncio.sleep(1) via asyncio.run()
"""

import subprocess
import sys
import asyncio
import os
from pathlib import Path
import socket


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


async def wait_for_port(
    port: int,
    timeout: float = 30.0,
    interval: float = 0.25,
    *,
    label: str = "",
) -> bool:
    """
    Async polling loop — waits until a TCP port is accepting connections.

    REPLACES: time.sleep(2) flat wait after subprocess.Popen()
    Each poll does a non-blocking socket connect via asyncio.to_thread().
    Returns True if port opened within timeout, False otherwise.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        ready = await asyncio.to_thread(is_port_in_use, port)
        if ready:
            return True
        await asyncio.sleep(interval)
    print(f"⚠️  wait_for_port: port {port} ({label}) not ready after {timeout}s")
    return False


async def _async_main() -> None:
    """Async main — runs the full startup + keep-alive loop."""
    print("\n🚀 Starting Aj UI...")

    # Check for port conflicts before starting
    for port in [8010, 3000]:
        if is_port_in_use(port):
            print(f"⚠️  Port {port} is already in use!")
            print(f"   Please stop any existing Aj processes or run 'lsof -i :{port}' to find the culprit.")
            sys.exit(1)

    scaffold_path = Path(__file__).parent.parent.parent.parent.resolve()
    ui_path = scaffold_path.parent / "aj-ui"

    if not ui_path.exists():
        print(f"❌ Could not find UI folder at {ui_path}")
        sys.exit(1)

    print("  🟢 Starting Backend API (Port 8010)")
    venv_bin = scaffold_path / ".venv" / "bin"
    backend_cmd = str(venv_bin / "aj-server")

    if not venv_bin.exists():
        venv_bin = Path(sys.executable).parent
        backend_cmd = str(venv_bin / "aj-server")

    backend = subprocess.Popen(
        [backend_cmd],
        stdout=None,
        stderr=None,
        start_new_session=True,
    )

    # FIXED: time.sleep(2) → async port polling (non-blocking, up to 30s)
    backend_ready = await wait_for_port(8010, timeout=30.0, label="backend")
    if backend_ready:
        print("  ✅ Backend ready on port 8010")
    else:
        print("  ⚠️  Backend may still be starting...")

    # The UI is a static export (output: "export"), so the build lands in out/
    # and "next start" cannot serve it.
    ui_out = ui_path / "out"
    if not (ui_out / "index.html").exists():
        print("  ⚠️  Production build not found. Building now...")
        subprocess.run(
            ["/bin/zsh", "-c", "source ~/.zshrc 2>/dev/null; npm run build"],
            cwd=str(ui_path),
        )
        if not (ui_out / "index.html").exists():
            print("  ❌ UI build failed — see the output above.")
            backend.terminate()
            sys.exit(1)

    print("  🟢 Starting Frontend Web App (Port 3000) — Production Mode")
    frontend = subprocess.Popen(
        [sys.executable, "-m", "http.server", "3000",
         "--bind", "127.0.0.1", "--directory", str(ui_out)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    # FIXED: time.sleep(2) flat wait → async port polling
    frontend_ready = await wait_for_port(3000, timeout=30.0, label="frontend")
    if frontend_ready:
        print("\n✅ Aj is running! Open your browser to:")
        print("   👉 http://localhost:3000")
    else:
        print("\n⚠️  Frontend may still be starting. Try http://localhost:3000 in a moment.")

    print("\nPress Ctrl+C to stop both servers.")

    import signal

    try:
        # FIXED: time.sleep(1) blocking loop → await asyncio.sleep(1)
        while True:
            if backend.poll() is not None or frontend.poll() is not None:
                print("\n⚠️  One of the servers exited unexpectedly.")
                break
            await asyncio.sleep(1)    # non-blocking keep-alive
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\n\n🛑 Stopping Aj servers...")
    finally:
        try:
            os.killpg(os.getpgid(frontend.pid), signal.SIGTERM)
        except Exception:
            frontend.terminate()
        try:
            os.killpg(os.getpgid(backend.pid), signal.SIGTERM)
        except Exception:
            backend.terminate()
        print("✅ Servers stopped.")


def main() -> None:
    """Sync entry point — runs the async main via asyncio.run()."""
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
