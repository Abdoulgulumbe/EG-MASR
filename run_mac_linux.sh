#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Setting up EG-MASR (first time takes a while)..."
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python egmasr.py run
echo
echo 'Finished. Zip the "outputs" folder and send it back.'
