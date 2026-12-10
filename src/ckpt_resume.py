"""Shared step-based resume cursor for long GPU phases (v3-B + Phase 5).

`HANDOFF.md` 1.3 requires a durable resume checkpoint at least every
`<= 25-50` items or `<= 15-20` minutes in every training phase. A checkpoint
written mid-epoch must therefore store the zero-based epoch index and the
number of already completed chunks inside that epoch, otherwise resume would
replay (or skip) finished wells.

Legacy payloads only stored `epoch` = number of completed epochs. They keep
working: `resolve_resume_cursor` falls back to `(epoch, 0)` when the payload
has no `in_epoch` marker.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

DEFAULT_SAVE_EVERY_STEPS = 1000
DEFAULT_SAVE_EVERY_MIN = 15.0


@dataclass(frozen=True)
class ResumeCursor:
    """Restart position: epoch index (0-based) + chunks already completed."""

    epoch: int = 0
    chunk: int = 0
    global_step: int = 0

    def __post_init__(self) -> None:
        if self.epoch < 0 or self.chunk < 0 or self.global_step < 0:
            raise ValueError(f"negative resume cursor values: {self}")


def resolve_resume_cursor(ckpt: Mapping[str, Any] | None) -> ResumeCursor:
    """Map a checkpoint payload to its restart position.

    New payloads set `in_epoch=True`, `epoch_index=<0-based>` and
    `chunk_pos=<completed chunks in that epoch>`. Legacy payloads set only
    `epoch=<completed epochs>` and must restart at the epoch boundary.
    """
    if not ckpt:
        return ResumeCursor()
    step = max(0, int(ckpt.get("global_step", 0) or 0))
    if bool(ckpt.get("in_epoch", False)):
        epoch = int(ckpt.get("epoch_index", -1) or -1)
        if epoch < 0:
            raise ValueError("in_epoch=True checkpoint is missing 'epoch_index'")
        return ResumeCursor(epoch=epoch, chunk=max(0, int(ckpt.get("chunk_pos", 0) or 0)), global_step=step)
    return ResumeCursor(epoch=max(0, int(ckpt.get("epoch", 0) or 0)), chunk=0, global_step=step)


def should_checkpoint(
    global_step: int,
    last_save_step: int,
    now_s: float,
    last_save_s: float,
    every_steps: int = DEFAULT_SAVE_EVERY_STEPS,
    every_min: float = DEFAULT_SAVE_EVERY_MIN,
) -> bool:
    """True when the step or wall-clock budget since the last save is used up."""
    if every_steps > 0 and int(global_step) - int(last_save_step) >= int(every_steps):
        return True
    if every_min > 0 and float(now_s) - float(last_save_s) >= float(every_min) * 60.0:
        return True
    return False


def chunks_to_run(n_chunks: int, start_chunk: int) -> range:
    """Chunk indices to execute after a resume; empty when the epoch is done."""
    n = max(0, int(n_chunks))
    return range(min(max(0, int(start_chunk)), n), n)


def build_ckpt_payload(
    base: Mapping[str, Any],
    *,
    epoch_index: int,
    chunk_pos: int,
    global_step: int,
    in_epoch: bool,
    total_chunks: int,
) -> dict[str, Any]:
    """Payload for `last.pt`; keeps legacy `epoch` = completed epochs for v2 tools."""
    payload = dict(base)
    payload["epoch"] = int(epoch_index) + (0 if in_epoch else 1)
    payload["epoch_index"] = int(epoch_index)
    payload["chunk_pos"] = int(chunk_pos)
    payload["total_chunks"] = int(total_chunks)
    payload["in_epoch"] = bool(in_epoch)
    payload["global_step"] = int(global_step)
    return payload
