#!/bin/bash
set -e

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

# Phase 1: install TF + all its deps (pulls typing-extensions 4.5 and numpy<=1.24.3)
pip install -r requirements-tf.txt

# Phase 2: install all other deps (may warn about typing-extensions but installs fine)
pip install -r requirements.txt

# Phase 3: force typing-extensions up to >=4.8 — TF 2.13 works fine with it
# (its constraint is overly conservative; the API it uses was stable since 4.0)
pip install --force-reinstall "typing-extensions>=4.8.0"

echo ""
echo ">>> Environment ready. Activate with: source venv/bin/activate"
echo ">>> Next: place kaggle.json at ~/.kaggle/kaggle.json, then run:"
echo "    python3 src/download_data.py"
