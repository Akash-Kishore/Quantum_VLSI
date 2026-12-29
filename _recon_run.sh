#!/bin/bash
# Temporary reconnaissance test runner (deleted after this pass).
cd /mnt/d/Projects/Quantum_VLSI || exit 1
PY=/home/akash_kishore/miniconda3/envs/grover-vlsi/bin/python
for m in "$@"; do
  echo "########## $m"
  timeout 1800 "$PY" -m "$m" > /tmp/recon_out.txt 2>&1
  echo "EXIT=$?"
  tail -22 /tmp/recon_out.txt
done
