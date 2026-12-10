"""Tests for step-based resume cursors shared by v3-B and Phase 5 (`src/ckpt_resume.py`)."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ckpt_resume import (
    ResumeCursor,
    build_ckpt_payload,
    chunks_to_run,
    resolve_resume_cursor,
    should_checkpoint,
)


def test_legacy_epoch_checkpoint_restarts_at_epoch_boundary() -> None:
    cur = resolve_resume_cursor({"epoch": 1, "global_step": 420})
    assert cur == ResumeCursor(epoch=1, chunk=0, global_step=420)


def test_mid_epoch_checkpoint_resumes_at_completed_chunk() -> None:
    payload = build_ckpt_payload(
        {"model": "x"},
        epoch_index=1,
        chunk_pos=3,
        global_step=777,
        in_epoch=True,
        total_chunks=8,
    )
    assert payload["epoch"] == 1  # legacy field = completed epochs
    assert resolve_resume_cursor(payload) == ResumeCursor(epoch=1, chunk=3, global_step=777)
    assert chunks_to_run(8, 3) == range(3, 8)


def test_completed_epoch_checkpoint_starts_next_epoch() -> None:
    payload = build_ckpt_payload(
        {},
        epoch_index=0,
        chunk_pos=5,
        global_step=500,
        in_epoch=False,
        total_chunks=5,
    )
    assert payload["epoch"] == 1
    assert resolve_resume_cursor(payload) == ResumeCursor(epoch=1, chunk=0, global_step=500)


def test_missing_payload_fields_default_to_fresh_start() -> None:
    assert resolve_resume_cursor(None) == ResumeCursor()
    assert resolve_resume_cursor({}) == ResumeCursor()
    assert resolve_resume_cursor({"epoch": -3}) == ResumeCursor()


def test_in_epoch_without_epoch_index_is_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_resume_cursor({"in_epoch": True, "chunk_pos": 2})
    with pytest.raises(ValueError):
        ResumeCursor(epoch=-1)


def test_chunks_to_run_never_replays_finished_work() -> None:
    assert chunks_to_run(4, 0) == range(0, 4)
    assert chunks_to_run(4, 4) == range(4, 4)
    assert list(chunks_to_run(4, 99)) == []
    assert list(chunks_to_run(0, 0)) == []


def test_should_checkpoint_by_steps_and_time() -> None:
    assert should_checkpoint(1000, 0, 100.0, 99.0, every_steps=1000, every_min=15.0)
    assert not should_checkpoint(999, 0, 100.0, 99.0, every_steps=1000, every_min=15.0)
    assert should_checkpoint(5, 4, 1000.0, 0.0, every_steps=1000, every_min=15.0)
    assert not should_checkpoint(5, 4, 1000.0, 950.0, every_steps=1000, every_min=15.0)
    # disabled budgets never fire
    assert not should_checkpoint(10**9, 0, 10**9, 0.0, every_steps=0, every_min=0.0)


def test_train_v3b_exposes_durable_checkpoint_args() -> None:
    from scripts.train_v3b_embedding import train_v3b_embedding

    params = inspect.signature(train_v3b_embedding).parameters
    assert params["save_every_steps"].default == 1000
    assert params["save_every_min"].default == 15.0
