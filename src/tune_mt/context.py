"""Conversation context: previous source sentences of the same group. One implementation for train and infer."""

from __future__ import annotations


def train_context(idx: int, k: int, run_start: list) -> range:
    """Rows used as context for training row `idx`: up to k previous rows of its contiguous group run."""
    if k <= 0:
        return range(idx, idx)
    return range(max(run_start[idx], idx - k), idx)


def infer_context(i: int, lines: list, groups: list | None, k: int) -> list:
    """Up to k previous non-blank lines of the same group as line i (nearest last)."""
    if k <= 0:
        return []
    ctx, j = [], i - 1
    while j >= 0 and len(ctx) < k and (groups is None or groups[j] == groups[i]):
        if lines[j].strip():
            ctx.append(lines[j])
        j -= 1
    return ctx[::-1]
