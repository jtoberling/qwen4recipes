#!/usr/bin/env bash
# run.sh — executed inside the container before `vllm serve`.
#
# Installs the interpreter patch carried alongside this script. Shipping it as
# a mod (instead of bind-mounting a host file) is what lets the recipe travel:
# no host path, nothing to provision on the target machine.
set -euo pipefail

DEST="/etc/python3.12/sitecustomize.py"
SRC="$(dirname "$0")/sitecustomize.py"

if [[ ! -f "$SRC" ]]; then
  echo "[ERROR] sitecustomize.py missing next to run.sh" >&2
  exit 1
fi

if [[ -f "$DEST" ]]; then
  cp "$DEST" "$DEST.orig"
fi

cp "$SRC" "$DEST"
echo "[INFO] installed $DEST (previous copy kept at $DEST.orig)"