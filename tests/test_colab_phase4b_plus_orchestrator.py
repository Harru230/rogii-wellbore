"""Tests for `scripts/colab_run_phase4b_plus_and_v3b.py` and its Colab notebook."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.colab_run_phase4b_plus_and_v3b import (
    choose_gpu_profile,
    should_extract_b01_b10_member,
    should_extract_metric_only_member,
)


def test_should_extract_b01_b10_member() -> None:
    assert should_extract_b01_b10_member("train_curves_b01.csv") is True
    assert should_extract_b01_b10_member("train_curves_b10.csv") is True
    assert should_extract_b01_b10_member("./train_images_b03/abc.tif") is True

    assert should_extract_b01_b10_member("train_curves_b11.csv") is False
    assert should_extract_b01_b10_member("train_curves_b12.csv") is False
    assert should_extract_b01_b10_member("train_images_b11/abc.tif") is False
    assert should_extract_b01_b10_member("train_images_b12/abc.tif") is False
    assert should_extract_b01_b10_member("train_masks_b01/abc.png") is False
    assert should_extract_b01_b10_member("__MACOSX/train_images_b01/._abc.tif") is False

    assert should_extract_metric_only_member("metric.py") is True
    assert should_extract_metric_only_member("metric_native.rs") is True
    assert should_extract_metric_only_member("test_images_01/foo.tif") is False


def test_choose_gpu_profile() -> None:
    p_a100 = choose_gpu_profile(vram_gb=48.0, ram_gb=80.0, cpu_count=12)
    assert p_a100["tile_batch"] == 6
    assert p_a100["micro_batch"] == 8
    assert p_a100["grad_accum"] == 1

    p_l4 = choose_gpu_profile(vram_gb=24.0, ram_gb=50.0, cpu_count=8)
    assert p_l4["tile_batch"] == 4
    assert p_l4["micro_batch"] == 4
    assert p_l4["grad_accum"] == 2

    p_t4 = choose_gpu_profile(vram_gb=15.0, ram_gb=16.0, cpu_count=4)
    assert p_t4["tile_batch"] == 2
    assert p_t4["micro_batch"] == 2
    assert p_t4["grad_accum"] == 4


def test_phase4b_plus_notebook_json_and_sha_sync() -> None:
    nb_path = REPO_ROOT / "notebooks" / "rogii_gpu_phase4b_plus_and_v3b.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    src = "".join(nb["cells"][1]["source"])
    assert "MODE = \"phase4b-plus\"" in src
    assert "adamppal/rogii-phase4b-plus-code" in src
    assert "runtime.unassign()" in src

    tgz = REPO_ROOT / "work" / "kaggle_phase4b_plus_code" / "rogii_phase4b_plus_repo.tgz.bin"
    if tgz.is_file():
        sha = hashlib.sha256(tgz.read_bytes()).hexdigest()[:8]
        assert f'.startswith("{sha}")' in src
