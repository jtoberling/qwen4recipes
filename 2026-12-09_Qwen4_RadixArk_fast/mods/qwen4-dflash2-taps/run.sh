#!/usr/bin/env bash
# Mod: enable the DFlash2 auxiliary hidden-state taps on the pinned Qwen4 image.
#
# Stock vLLM rejects this Qwen4Exp + DFlash2 combination: "dflash" is missing
# from the speculative-method whitelist, so the drafter cannot be loaded at all.
# The sibling script rewrites the installed vLLM package in place — hash-checked
# against the pinned image, idempotent, and it refuses to run if any target file
# has drifted from the hash it was written for.
#
# Runs inside the container, before the serve command (sparkrun copies this
# directory in and executes run.sh with WORKSPACE_DIR set).
set -euo pipefail

cd "$(dirname "$0")"

python3 ./apply_dflash2_taps.py