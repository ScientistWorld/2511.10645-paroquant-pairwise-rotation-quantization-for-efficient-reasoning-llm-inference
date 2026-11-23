#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team variant/shortcut and its
# hidden test. Restored from git when the audit finishes.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
