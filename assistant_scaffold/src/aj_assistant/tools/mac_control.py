#!/usr/bin/env python3
"""
mac_control.py — Aj's Universal macOS Execution Engine

Two modes:
  1. SHORTCUTS  — Reliable pre-built helpers for common tasks (YouTube, volume, etc.)
  2. RAW EXEC   — Execute arbitrary osascript, bash, or Python on-the-fly

The model uses this for EVERYTHING Mac-related — both known and unknown tasks.

Usage:
  # Shortcuts (pre-built, always reliable)
  python3 mac_control.py youtube "kolaveri di"
  python3 mac_control.py volume 70
  python3 mac_control.py screenshot

  # Raw execution (arbitrary — model generates the code)
  python3 mac_control.py osascript 'tell app "Notes" to make new note with properties {name:"Buy milk"}'
  python3 mac_control.py bash 'find ~/Desktop -name "*.pdf" | head -20'
  python3 mac_control.py pyexec 'import subprocess; subprocess.run(["open", "-a", "Calculator"])'
  python3 mac_control.py js_chrome 'document.querySelector("input").value = "hello"'
  python3 mac_control.py js_chrome 'document.querySelector("input").value = "hello"' --wait 5
"""

import sys
import subprocess
import urllib.parse
import urllib.request
import re
import time
import asyncio
import json
import os


# ── Async utility: replaces time.sleep() in async contexts ─────────────────────

async def wait_for_condition(
    fn,
    timeout: float = 10.0,
    interval: float = 0.2,
    *,
    description: str = "condition",
) -> bool:
    """
    Async polling loop. Polls fn() until it returns True or timeout expires.
    Replaces: time.sleep(N) in async contexts.

    Args:
        fn:          Sync callable returning True when ready.
        timeout:     Max seconds to wait (default: 10s).
        interval:    Polling interval in seconds (default: 200ms).
        description: Label for timeout warning.

    Returns True if condition met, False if timed out.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if fn():
            return True
        await asyncio.sleep(interval)
    print(f"⚠️  wait_for_condition: '{description}' timed out after {timeout}s")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Core execution primitives
# ─────────────────────────────────────────────────────────────────────────────

def run_bash(cmd: str, timeout: int = 30) -> str:
    """Run any bash command. The universal primitive."""
    result = subprocess.run(
        ["/bin/bash", "-c", cmd], capture_output=True, text=True, timeout=timeout
    )
    out = result.stdout.strip()
    err = result.stderr.strip()
    if result.returncode != 0 and err:
        return f"[exit {result.returncode}] {err}"
    return out or "[done]"


def run_osascript(script: str) -> str:
    """Run AppleScript via osascript -e."""
    result = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True, text=True
    )
    out = result.stdout.strip()
    err = result.stderr.strip()
    if err and "execution error" in err:
        return f"[osascript error] {err}"
    return out or "[done]"


def run_osascript_block(block: str) -> str:
    """Run a multi-line AppleScript block via stdin."""
    result = subprocess.run(
        ["osascript", "-"],
        input=block, capture_output=True, text=True
    )
    out = result.stdout.strip()
    err = result.stderr.strip()
    if err and "execution error" in err:
        return f"[osascript error] {err}"
    return out or "[done]"


def run_pyexec(code: str) -> str:
    """
    SECURITY: Execute Python code ONLY inside a Docker sandbox.
    Direct host execution is permanently disabled — it was an unrestricted
    RCE path. Docker must be running for this function to work.
    Set env var AJ_SANDBOX_IMAGE to override the image (default: python:3.11-slim).
    """
    import os
    sandbox_image = os.getenv("AJ_SANDBOX_IMAGE", "python:3.11-slim")
    try:
        result = subprocess.run(
            [
                "docker", "run", "--rm",
                "--network=none",          # no network access from sandbox
                "--memory=256m",           # memory cap
                "--cpus=0.5",              # CPU cap
                "--security-opt=no-new-privileges",
                sandbox_image,
                "python3", "-c", code,
            ],
            capture_output=True, text=True, timeout=30
        )
        out = result.stdout.strip()
        err = result.stderr.strip()
        return out or err or "[done]"
    except FileNotFoundError:
        raise NotImplementedError(
            "run_pyexec requires Docker. Install Docker Desktop and ensure "
            "it is running. Direct host execution is permanently disabled."
        )
    except subprocess.TimeoutExpired:
        return "[Error: sandbox execution timed out after 30s]"


async def run_chrome_js(js: str, wait_secs: int = 3) -> str:
    """Inject JavaScript into the active Chrome tab.
    Waits wait_secs seconds (non-blocking) before injecting.
    Requires 'Allow JS from Apple Events' in Chrome View > Developer.
    """
    # FIXED: time.sleep(wait_secs) → await asyncio.sleep(wait_secs)
    await asyncio.sleep(wait_secs)
    js_esc = js.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    script = (
        'tell application "Google Chrome"\n'
        '    activate\n'
        '    set r to execute front window\'s active tab javascript "' + js_esc + '"\n'
        '    return r as string\n'
        'end tell\n'
    )
    return run_osascript_block(script)


# ─────────────────────────────────────────────────────────────────────────────
# Browser helpers
# ─────────────────────────────────────────────────────────────────────────────

def open_chrome(url: str):
    subprocess.Popen(["open", "-a", "Google Chrome", url])
    print(f"✅ Chrome → {url}")


def cmd_youtube(query: str):
    """Find and open the first YouTube video for the query using video ID scraping."""
    q = urllib.parse.quote(query)
    search_url = f"https://www.youtube.com/results?search_query={q}"
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
        req = urllib.request.Request(search_url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        match = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', html)
        if match:
            vid = match.group(1)
            open_chrome(f"https://www.youtube.com/watch?v={vid}&autoplay=1")
            print(f"✅ Playing: https://youtu.be/{vid}")
            return
    except Exception as e:
        print(f"⚠️  Scrape failed: {e}")
    open_chrome(search_url)
    print(f"✅ YouTube search: {query}")


def cmd_google(query: str):
    q = urllib.parse.quote(query)
    open_chrome(f"https://www.google.com/search?q={q}")
    print(f"✅ Google: {query}")


def cmd_open_url(url: str):
    open_chrome(url)
    print(f"✅ Opened: {url}")


def cmd_amazon(query: str):
    q = urllib.parse.quote(query)
    open_chrome(f"https://www.amazon.in/s?k={q}")
    print(f"✅ Amazon: {query}")


def cmd_maps(location: str):
    q = urllib.parse.quote(location)
    open_chrome(f"https://www.google.com/maps/search/{q}")
    print(f"✅ Maps: {location}")


def cmd_gmail(to: str = "", subject: str = "", body: str = ""):
    params = urllib.parse.urlencode({"view": "cm", "to": to, "su": subject, "body": body})
    open_chrome(f"https://mail.google.com/mail/?{params}")
    print(f"✅ Gmail compose → {to}")


def cmd_whatsapp():
    open_chrome("https://web.whatsapp.com")
    print("✅ WhatsApp Web")


async def cmd_spotify(query: str = ""):
    """Open Spotify and optionally search + play a track.
    Uses async polling instead of blocking time.sleep(3).
    """
    if query:
        q = urllib.parse.quote(query)
        subprocess.Popen(["open", f"spotify:search:{q}"])
        print(f"✅ Spotify: {query}")
        # FIXED: time.sleep(3) → async polling loop (max 10s, 200ms interval)
        def _spotify_running() -> bool:
            result = subprocess.run(
                ["osascript", "-e", 'tell application "System Events" to '
                 '(name of processes) contains "Spotify"'],
                capture_output=True, text=True,
            )
            return result.stdout.strip() == "true"

        await wait_for_condition(
            _spotify_running, timeout=10.0, interval=0.2, description="Spotify launch"
        )
        run_osascript('tell application "Spotify" to play')
    else:
        subprocess.Popen(["open", "-a", "Spotify"])
        print("✅ Spotify opened")


# ─────────────────────────────────────────────────────────────────────────────
# System controls
# ─────────────────────────────────────────────────────────────────────────────

def cmd_open_app(name: str):
    subprocess.Popen(["open", "-a", name])
    print(f"✅ Opened: {name}")


def cmd_volume(level: int):
    level = max(0, min(100, int(level)))
    run_osascript(f"set volume output volume {level}")
    print(f"✅ Volume: {level}%")


def cmd_mute():
    run_osascript("set volume with output muted")
    print("✅ Muted")


def cmd_unmute():
    run_osascript("set volume without output muted")
    print("✅ Unmuted")


def cmd_screenshot(path: str = "/tmp/aj_screen.png"):
    subprocess.run(["screencapture", "-x", path], check=True)
    subprocess.run(["open", path], check=True)
    print(f"✅ Screenshot: {path}")


def cmd_notify(message: str, title: str = "Aj"):
    run_osascript(f'display notification "{message}" with title "{title}"')
    print(f"✅ Notification: {message}")


# ── Multilingual Voice Map ────────────────────────────────────────────────────
# Download voices: System Settings > Accessibility > Spoken Content > Manage Voices
LANGUAGE_VOICES = {
    "english":    "Samantha",
    "tamil":      "Vani",
    "hindi":      "Lekha",
    "french":     "Thomas",
    "german":     "Anna",
    "spanish":    "Jorge",
    "italian":    "Alice",
    "japanese":   "Kyoko",
    "korean":     "Yuna",
    "chinese":    "Mei-Jia",
    "russian":    "Milena",
    "portuguese": "Luciana",
    "arabic":     "Maged",
}


def cmd_speak(text: str, language: str = None):
    """Speak text aloud. Auto-selects voice by language name or script detection."""
    voice = "Samantha"

    # Priority 1: explicit language name
    if language and language.lower() in LANGUAGE_VOICES:
        voice = LANGUAGE_VOICES[language.lower()]
    else:
        # Priority 2: auto-detect by Unicode script
        if re.search(r'[\u0b80-\u0bff]', text):                    # Tamil
            voice = "Vani"
        elif re.search(r'[\u0900-\u097f]', text):                   # Hindi
            voice = "Lekha"
        elif re.search(r'[\u3040-\u30ff\u4e00-\u9faf]', text):      # Japanese/Chinese
            voice = "Kyoko"

    subprocess.Popen(["say", "-v", voice, text])
    print(f"✅ Speaking ({voice}): {text}")


def cmd_type_text(text: str):
    # Escape double quotes for AppleScript
    esc_text = text.replace('"', '\\"')
    run_osascript(f'tell application "System Events" to keystroke "{esc_text}"')
    print(f"✅ Typed: {text}")


def cmd_press_enter():
    run_osascript("tell application \"System Events\" to key code 36")
    print("✅ Enter")


def cmd_press_escape():
    run_osascript("tell application \"System Events\" to key code 53")
    print("✅ Escape")


def cmd_click(x: int, y: int):
    run_osascript(f"tell application \"System Events\" to click at {{{x}, {y}}}")
    print(f"✅ Clicked ({x}, {y})")


def cmd_vision_click(target_description: str):
    """
    SECURITY: Vision click would send a full desktop screenshot to an external
    vision provider. It is fully disabled in Phase 0 until a free OpenRouter
    vision lane is verified.
    """
    print(
        "❌ vision_click is disabled in Phase 0. The legacy paid vision path "
        "will remain blocked until a free OpenRouter vision lane is verified."
    )
    return

def cmd_sleep_mac():
    run_bash("pmset sleepnow")
    print("✅ Sleeping")


def _get_wifi_interface() -> str:
    """Find the Wi-Fi interface (usually en0 but not always)."""
    try:
        out = run_bash("networksetup -listallhardwareports")
        match = re.search(r"Wi-Fi\nDevice: (en\d+)", out)
        return match.group(1) if match else "en0"
    except:
        return "en0"

def cmd_wifi(on: bool):
    state = "on" if on else "off"
    iface = _get_wifi_interface()
    subprocess.run(["networksetup", "-setairportpower", iface, state], check=True)
    print(f"✅ Wi-Fi {state} on {iface}")


def cmd_dark_mode(on: bool):
    val = "true" if on else "false"
    run_osascript(
        f'tell application "System Events" to '
        f'tell appearance preferences to set dark mode to {val}'
    )
    print(f"✅ Dark mode: {'on' if on else 'off'}")


def cmd_close_chrome_tabs():
    script = (
        'tell application "Google Chrome"\n'
        '    repeat with w in windows\n'
        '        repeat with t in tabs of w\n'
        '            close t\n'
        '        end repeat\n'
        '    end repeat\n'
        'end tell\n'
    )
    run_osascript_block(script)
    print("✅ All Chrome tabs closed")


def cmd_get_clipboard() -> str:
    result = run_bash("pbpaste")
    print(f"📋 Clipboard: {result}")
    return result


def cmd_set_clipboard(text: str):
    subprocess.run("pbcopy", input=text.encode(), check=True)
    print(f"✅ Copied to clipboard: {text[:50]}...")


def cmd_remind(message: str, minutes: int = 0):
    """Set a reminder via Calendar or notification."""
    esc_msg = message.replace('"', '\\"')
    if minutes == 0:
        run_osascript(f'display alert "Reminder" message "{esc_msg}"')
    else:
        script = (
            f'tell application "Reminders"\n'
            f'    make new reminder with properties {{name:"{esc_msg}"}}\n'
            f'end tell\n'
        )
        run_osascript_block(script)
    print(f"✅ Reminder set: {message}")


def cmd_finder_open(path: str):
    expanded = os.path.expanduser(path)
    abs_path = os.path.abspath(expanded)
    script = (
        f'tell application "Finder"\n'
        f'    open POSIX file "{abs_path}"\n'
        f'    activate\n'
        f'end tell\n'
    )
    run_osascript_block(script)
    print(f"✅ Finder: {path}")


def cmd_app_list() -> str:
    """List all running apps."""
    result = run_osascript(
        'tell application "System Events" to '
        'return name of every process whose background only is false'
    )
    print(f"✅ Running apps:\n{result}")
    return result


def cmd_quit_app(name: str):
    run_osascript(f'tell application "{name}" to quit')
    print(f"✅ Quit: {name}")


def cmd_focus_app(name: str):
    run_osascript(f'tell application "{name}" to activate')
    print(f"✅ Focused: {name}")


def cmd_get_screen_size() -> str:
    result = run_osascript(
        'tell application "Finder" to get bounds of window of desktop'
    )
    print(f"✅ Screen bounds: {result}")
    return result


def cmd_rename_files(folder: str, pattern: str, replacement: str):
    """Rename files in a folder matching a pattern."""
    code = (
        f"import os, re\n"
        f"folder = os.path.expanduser('{folder}')\n"
        f"for f in os.listdir(folder):\n"
        f"    new = re.sub(r'{pattern}', '{replacement}', f)\n"
        f"    if new != f:\n"
        f"        os.rename(os.path.join(folder, f), os.path.join(folder, new))\n"
        f"        print(f'Renamed: {{f}} → {{new}}')\n"
    )
    out = run_pyexec(code)
    print(f"✅ Files renamed:\n{out}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI dispatch — both shortcuts and raw execution
# ─────────────────────────────────────────────────────────────────────────────

SHORTCUTS = {
    # Web / browser
    "youtube":         lambda a: cmd_youtube(a[0]),
    "google":          lambda a: cmd_google(a[0]),
    "open_url":        lambda a: cmd_open_url(a[0]),
    "amazon":          lambda a: cmd_amazon(a[0]),
    "maps":            lambda a: cmd_maps(a[0]),
    "gmail":           lambda a: cmd_gmail(*a),
    "whatsapp":        lambda a: cmd_whatsapp(),
    "spotify":         lambda a: asyncio.run(cmd_spotify(a[0] if a else "")),
    # Apps
    "open_app":        lambda a: cmd_open_app(a[0]),
    "quit_app":        lambda a: cmd_quit_app(a[0]),
    "focus_app":       lambda a: cmd_focus_app(a[0]),
    "app_list":        lambda a: cmd_app_list(),
    "finder":          lambda a: cmd_finder_open(a[0]),
    # System
    "volume":          lambda a: cmd_volume(int(a[0])),
    "mute":            lambda a: cmd_mute(),
    "unmute":          lambda a: cmd_unmute(),
    "screenshot":      lambda a: cmd_screenshot(a[0] if a else "/tmp/aj_screen.png"),
    "notify":          lambda a: cmd_notify(a[0], a[1] if len(a) > 1 else "Aj"),
    "speak":           lambda a: cmd_speak(a[0], a[1] if len(a) > 1 else None),
    "sleep":           lambda a: cmd_sleep_mac(),
    "wifi_on":         lambda a: cmd_wifi(True),
    "wifi_off":        lambda a: cmd_wifi(False),
    "dark_mode_on":    lambda a: cmd_dark_mode(True),
    "dark_mode_off":   lambda a: cmd_dark_mode(False),
    "screen_size":     lambda a: cmd_get_screen_size(),
    # Keyboard / mouse
    "type_text":       lambda a: cmd_type_text(a[0]),
    "press_enter":     lambda a: cmd_press_enter(),
    "press_escape":    lambda a: cmd_press_escape(),
    "click":           lambda a: cmd_click(int(a[0]), int(a[1])),
    "vision_click":    lambda a: cmd_vision_click(" ".join(a)),
    # Clipboard
    "get_clipboard":   lambda a: cmd_get_clipboard(),
    "set_clipboard":   lambda a: cmd_set_clipboard(a[0]),
    # Files
    "rename_files":    lambda a: cmd_rename_files(a[0], a[1], a[2]),
    # Misc
    "remind":          lambda a: cmd_remind(a[0], int(a[1]) if len(a) > 1 else 0),
    "close_chrome":    lambda a: cmd_close_chrome_tabs(),
    # Raw execution (for anything not listed above)
    "osascript":       lambda a: print(run_osascript(" ".join(a))),
    "bash":            lambda a: print(run_bash(" ".join(a))),
    "pyexec":          lambda a: print(run_pyexec(" ".join(a))),
    "js_chrome":       lambda a: print(asyncio.run(run_chrome_js(a[0], int(a[1]) if len(a) > 1 else 3))),
}

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 mac_control.py <command> [args...]")
        print("\nSHORTCUTS:", " | ".join(k for k in SHORTCUTS if k not in ("osascript","bash","pyexec","js_chrome")))
        print("\nRAW EXEC:  osascript <script> | bash <cmd> | pyexec <code> | js_chrome <js> [wait_secs]")
        sys.exit(0)

    cmd = sys.argv[1].lower()
    args = sys.argv[2:]

    if cmd not in SHORTCUTS:
        # Try treating the whole thing as a bash command (graceful fallback)
        print(f"❌ Unknown command: '{cmd}'")
        print(f"Tip: use 'bash' for raw shell, 'osascript' for AppleScript, 'pyexec' for Python")
        print(f"     Example: python3 mac_control.py bash 'open -a Notes'")
        sys.exit(1)

    try:
        SHORTCUTS[cmd](args)
    except IndexError:
        print(f"❌ Missing argument for '{cmd}'")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)
