#!/usr/bin/env bash
# Mod: give every request a default thinking-token budget on the pinned image.
#
# Stock vLLM treats a missing thinking_token_budget as -1, i.e. "think forever".
# On long high-reasoning-effort agent runs that is what lets a model loop inside
# its own reasoning block. The cap is read from QWEN4_DEFAULT_THINKING_BUDGET at
# request time, so it can be changed in the recipe's env: block without touching
# this mod; 0 restores the stock unlimited default.
#
# The patch is hash-checked against the pinned image and idempotent; it refuses
# to run if thinking_budget.py has drifted from the hash it was written for.
#
# Runs inside the container, before the serve command.
set -euo pipefail

cd "$(dirname "$0")"

python3 ./apply_thinking_budget.py