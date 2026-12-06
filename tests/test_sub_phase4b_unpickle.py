"""Regression test for unpickling `__main__`-pickled Phase 4b models inside `spawn` workers."""
from __future__ import annotations

import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

from scripts import kaggle_sub_phase4b as sub_mod


def _check_worker_ctx(_arg: int) -> tuple[str, str, str]:
    ctx = sub_mod._SUB_CTX
    return (
        type(ctx["linker"]).__name__,
        type(ctx["ranker_union"]).__name__,
        str(ctx["stage"]),
    )


def test_spawn_worker_unpickles_main_bound_phase4b_classes(tmp_path: Path) -> None:
    pkl_path = tmp_path / "phase4b_trained_models.pkl"
    repo_root = Path(__file__).resolve().parents[1]
    script = f"""
import pickle, sys
sys.path.insert(0, {str(repo_root)!r})
sys.path.insert(0, {str(repo_root / "scripts")!r})
import kaggle_phase4b_b11_dev280 as p4b

EdgeLinkerGBDT = p4b.EdgeLinkerGBDT
WindowRanker2Round = p4b.WindowRanker2Round
EdgeLinkerGBDT.__module__ = "__main__"
WindowRanker2Round.__module__ = "__main__"

linker = EdgeLinkerGBDT.__new__(EdgeLinkerGBDT)
ranker = WindowRanker2Round.__new__(WindowRanker2Round)
payload = {{"linker": linker, "ranker_union": ranker, "tau_edge": 0.35}}
with open({str(pkl_path)!r}, "wb") as f:
    pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    assert pkl_path.is_file()

    pool = mp.get_context("spawn").Pool(
        processes=1,
        initializer=sub_mod._init_sub_p4b_worker,
        initargs=(str(pkl_path), "P4B_5_full_union_rank2r"),
    )
    try:
        res = pool.apply(_check_worker_ctx, (1,))
    finally:
        pool.close()
        pool.join()

    assert res == ("EdgeLinkerGBDT", "WindowRanker2Round", "P4B_5_full_union_rank2r")
