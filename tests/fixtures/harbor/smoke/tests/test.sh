#!/bin/bash
# Separate, network-less verifier: /app/calc comes from the agent's artifacts.
mkdir -p /logs/verifier
python3 /tests/verify.py
if [ ! -f /logs/verifier/reward.txt ]; then echo 0 > /logs/verifier/reward.txt; fi
exit 0
