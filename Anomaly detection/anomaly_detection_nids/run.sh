#!/usr/bin/env bash
set -e

cmd="${1:-help}"

if [[ "$cmd" == "setup" ]]; then
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  echo "Setup complete."
elif [[ "$cmd" == "app" ]]; then
  source .venv/bin/activate || true
  streamlit run gui/streamlit_app.py
elif [[ "$cmd" == "help" ]]; then
  cat <<'EOF'
Usage:
  bash run.sh setup   # create venv & install requirements
  bash run.sh app     # launch Streamlit GUI
EOF
else
  echo "Unknown command: $cmd"
  exit 1
fi
