#!/bin/bash
# ============================================================
# AJ Assistant — macOS Auto-Start Installer
# Run this once. After that, AJ starts automatically on login.
# ============================================================

set -e

PLIST_DIR="$HOME/Library/LaunchAgents"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
AJ_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "🤖 Installing AJ Assistant as a macOS background service..."
echo "   Project root: $AJ_ROOT"

# ── Step 1: Install Launch Agents ───────────────────────────────────────────
echo ""
echo "📋 Installing Launch Agents (auto-start on login)..."
mkdir -p "$PLIST_DIR"

# Patch the plist files with the actual paths before copying
for plist in "$SCRIPT_DIR"/*.plist; do
    name=$(basename "$plist")
    dest="$PLIST_DIR/$name"
    sed "s|/Users/hariharan|$HOME|g" "$plist" > "$dest"
    echo "   ✅ Installed $name → $dest"
done

# ── Step 2: Load them immediately (no reboot needed) ─────────────────────────
echo ""
echo "🚀 Starting services now (no reboot needed)..."
launchctl load -w "$PLIST_DIR/com.aj.backend.plist" 2>/dev/null && echo "   ✅ Backend started" || echo "   ⚠️  Backend: reload to start"
sleep 3  # Give backend 3s to boot before voice starts
launchctl load -w "$PLIST_DIR/com.aj.voice.plist"   2>/dev/null && echo "   ✅ Voice pipeline started" || echo "   ⚠️  Voice: reload to start"

# ── Step 3: Add Desktop App to Login Items ───────────────────────────────────
echo ""
echo "🖥  To make the AJ Desktop App auto-start:"
echo "   Build the app first:  cd $AJ_ROOT/../aj-ui && npm run desktop:build"
echo "   Then go to: System Settings → General → Login Items → Add AJ Assistant"
echo "   (Or run: open -a AJ\ Assistant after building)"

# ── Step 4: Microphone permission reminder ───────────────────────────────────
echo ""
echo "🎙  IMPORTANT: macOS requires microphone permission for voice."
echo "   When prompted, click 'Allow' for AJ Assistant."
echo "   If you miss it, go to: System Settings → Privacy & Security → Microphone"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Done! AJ will now auto-start every time you open your Mac."
echo ""
echo "   Say 'Hey AJ' or press Cmd+/ to activate."
echo ""
echo "   Logs:  tail -f /tmp/aj-backend.log"
echo "          tail -f /tmp/aj-voice.log"
echo ""
echo "   Stop:  launchctl unload ~/Library/LaunchAgents/com.aj.backend.plist"
echo "          launchctl unload ~/Library/LaunchAgents/com.aj.voice.plist"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
