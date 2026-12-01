#!/usr/bin/env bash
# Instala o projeto no Linux/macOS: ./setup.sh
set -euo pipefail

[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [ "$(uname)" = "Darwin" ]; then
  .venv/bin/python -m pip install torch
else
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/python -m pip install -r requirements-dev.txt
[ -f .env ] || cp .env.example .env

echo
echo "Pronto! Para iniciar:"
echo "  source .venv/bin/activate"
echo "  python -m app.cli serve"
echo "Depois abra http://127.0.0.1:8000"
