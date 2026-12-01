#!/bin/bash
# Double-click to open your HireSignal dashboard. Keep this window open while you use it; close it to stop the dashboard.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then echo "Run setup first:  bash setup.sh"; read -r; exit 1; fi
source .venv/bin/activate
echo "Starting HireSignal..."
hiresignal-app
