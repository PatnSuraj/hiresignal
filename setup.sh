#!/bin/bash
# HireSignal one-time setup for macOS.  Run once:  bash setup.sh
set -e
cd "$(dirname "$0")"
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3 || true)
if [ -z "$PY" ]; then echo "Python 3 is missing. Install it from https://www.python.org/downloads/macos/ and run this again."; exit 1; fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
  echo "HireSignal needs Python 3.10 or newer (you have $("$PY" --version)). Install it from https://www.python.org/downloads/macos/ and run this again."; exit 1
fi
echo "Using $("$PY" --version)"

# Keep your answers, master resume, settings and history: reuse an existing private folder if there is one
if [ ! -f private/profile.yaml ]; then
  for OLD in "$HOME/HireSignal/private" "$HOME/Downloads/HireSignal/private" "$HOME/Desktop/HireSignal/private" \
             "$HOME/Documents/HireSignal/private" "$HOME/hiresignal-repo/private" "$HOME/hiresignal/private" "$HOME/Downloads/hiresignal-repo/private"; do
    if [ -f "$OLD/profile.yaml" ] && [ "$OLD" != "$(pwd)/private" ]; then
      mkdir -p private && cp -R "$OLD/." private/
      echo "Copied your answers, resume, settings and history from $OLD"
      break
    fi
  done
fi
if [ ! -f private/profile.yaml ] && [ -d private_start ]; then
  mkdir -p private && cp -n private_start/* private/ && echo "Started your private folder from private_start/"
fi
mkdir -p private/past_resumes

"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e ".[dev]"
python -m playwright install chromium
chmod +x "Start HireSignal.command"

hiresignal schedule off >/dev/null 2>&1 || true   # searches run only when you click Search

echo ""
echo "Done. Double-click 'Start HireSignal.command' to open your dashboard."
echo "Your keys are kept in the Mac Keychain, so ones you added before still work. Click Search now when you want new jobs."
