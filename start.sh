#!/usr/bin/env bash
set -euo pipefail
echo "Starting crypto scanner at $(date -u)"
if [ -f .env ]; then
  echo "Loading .env"
  export $(grep -v '^#' .env | xargs)
fi
if [ -f requirements_file.txt ]; then
  pip install --upgrade pip
  pip install --no-cache-dir -r requirements_file.txt
fi
python crypto_scanner_bot.py --loop
