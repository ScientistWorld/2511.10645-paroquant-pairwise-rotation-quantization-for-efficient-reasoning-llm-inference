#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# Use: uv pip install --system <packages>

set -e

# CUDA 12.6 build of torch: runs the calibration on GPU and falls back to CPU
# (the evaluators run on either).
uv pip install --system --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0
# numpy: tensor utilities; tokenizers + pyarrow: build calibration pools and
# evaluation windows from the raw parquet / jsonl text (data/, eval/*/build_*.py).
uv pip install --system numpy tokenizers==0.21.1 pyarrow==20.0.0
