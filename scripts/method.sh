#!/bin/bash
# Run the paper's method (ParoQuant, W4 g128, K=8) on Qwen3-0.6B-Base with the
# benchmark's fixed calibration pool. Writes checkpoints/paroquant/quantized_model.pt.
# Needs a GPU (~10-30 min); extra arguments are passed to method/paroquant_llm.py.
set -e
cd /home/user
python method/paroquant_llm.py --out-dir checkpoints/paroquant "$@"
