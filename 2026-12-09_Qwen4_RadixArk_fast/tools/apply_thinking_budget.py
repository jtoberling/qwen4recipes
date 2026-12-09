#!/usr/bin/env python3
"""Give every request a default thinking-token budget on the pinned Qwen4 image.

Stock vLLM treats a missing `thinking_token_budget` as -1, i.e. "think forever".
On long high-reasoning-effort agent runs that is what lets a model loop inside
its own reasoning block. This patch replaces that unlimited default with a cap
(read from QWEN4_DEFAULT_THINKING_BUDGET, 65536 by default) so a runaway
reasoning block is cut off and forced to emit its reasoning-end token.

Idempotent and hash-checked against the pinned image's thinking_budget.py.
Set QWEN4_DEFAULT_THINKING_BUDGET=0 to restore stock behaviour without
reverting the patch.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")
THINKING_PATH = SITE / "v1/worker/gpu/sample/thinking_budget.py"

THINKING_SHA256 = (
    "89d4255450c1659c6d3f49dbfc0e8af5035904cdd98e3e8fc0a1bd21650203d0"
)
MARKER = "# [qwen4-spark-thinking-budget]"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 match for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_thinking_budget() -> None:
    text = THINKING_PATH.read_text()
    if MARKER in text:
        return
    digest = sha256_file(THINKING_PATH)
    if digest != THINKING_SHA256:
        raise RuntimeError(
            f"Unexpected thinking_budget.py sha256: {digest} "
            f"(expected {THINKING_SHA256})"
        )

    text = replace_once(
        text,
        "from typing import TYPE_CHECKING\n",
        f"import os  {MARKER}\nfrom typing import TYPE_CHECKING\n",
        "thinking_budget.py os import",
    )

    text = replace_once(
        text,
        "_COLD_SCAN_BLOCK = 1024\n",
        "_COLD_SCAN_BLOCK = 1024\n"
        "\n"
        f"{MARKER}\n"
        '# 0 disables the cap and restores the stock unlimited default.\n'
        '_DEFAULT_THINKING_BUDGET = int(\n'
        '    os.environ.get("QWEN4_DEFAULT_THINKING_BUDGET", "65536")\n'
        ")\n",
        "thinking_budget.py default constant",
    )

    text = replace_once(
        text,
        "        budget = sampling_params.thinking_token_budget\n"
        "        use_thinking_budget = budget is not None\n"
        "        self.use_thinking_budget[req_idx] = use_thinking_budget\n"
        "        if budget is None:\n"
        "            budget = -1\n",
        "        budget = sampling_params.thinking_token_budget\n"
        "        use_thinking_budget = budget is not None\n"
        f"        if budget is None and _DEFAULT_THINKING_BUDGET > 0:  {MARKER}\n"
        "            budget = _DEFAULT_THINKING_BUDGET\n"
        "            use_thinking_budget = True\n"
        "        self.use_thinking_budget[req_idx] = use_thinking_budget\n"
        "        if budget is None:\n"
        "            budget = -1\n",
        "thinking_budget.py add_request default",
    )

    compile(text, str(THINKING_PATH), "exec")
    THINKING_PATH.write_text(text)


def main() -> None:
    patch_thinking_budget()
    budget = os.environ.get("QWEN4_DEFAULT_THINKING_BUDGET", "65536")
    if MARKER not in THINKING_PATH.read_text():
        raise RuntimeError("thinking budget patch did not land")
    state = "off (stock unlimited)" if int(budget) <= 0 else f"{budget} tokens"
    print(f"apply_thinking_budget.py: default thinking budget {state}")


if __name__ == "__main__":
    main()