#!/bin/bash
# Reproduce the reference end to end (inside the compute container, GPU needed):
# data preparation, the paper's method, the calibrated baseline, and both
# evaluation slices. Assumes scripts/download.sh has been run.
set -e
cd /home/user
bash scripts/run.sh
