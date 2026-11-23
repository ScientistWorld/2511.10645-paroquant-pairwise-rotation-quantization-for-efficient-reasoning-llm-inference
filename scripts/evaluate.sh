#!/bin/bash
# Standard evaluation: scores every method on disk (each checkpoints/<method>/
# holding quantized_model.pt) on the visible development windows and writes
# scoring/scores.json. Uses only code in eval/ (no method code).
set -u
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores.json
