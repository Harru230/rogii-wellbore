import numpy as np
import pandas as pd

import scripts.kaggle_phase3d_v2_ensemble_dev280 as p3d


def test_fuse_vflip_tile_logits_equivariance():
    H, W = 12, 16
    rng = np.random.default_rng(7)
    o1 = rng.normal(size=(H, W)).astype(np.float32)
    o2 = rng.normal(size=(10, H, W)).astype(np.float32)

    # Construct an exact V-flip consistent response
    o1_vf = o1[::-1, :].copy()
    o2_vf = np.empty_like(o2)
    for c in range(6):
        o2_vf[c] = o2[c, ::-1, :]
    # Under y-flip, left/right swap and ux negates:
    o2_vf[6] = -o2[8, ::-1, :]
    o2_vf[7] = o2[9, ::-1, :]
    o2_vf[8] = -o2[6, ::-1, :]
    o2_vf[9] = o2[7, ::-1, :]

    stacked, aux = p3d.fuse_vflip_tile_logits(o1, o1_vf, o2, o2_vf)
    assert stacked.shape == (7, H, W)
    np.testing.assert_allclose(stacked[0], o1, atol=1e-6)
    np.testing.assert_allclose(stacked[1], o2[1], atol=1e-6)
    np.testing.assert_allclose(stacked[2], o2[0], atol=1e-6)
    np.testing.assert_allclose(stacked[3], 0.5 * (o1 + o2[1]), atol=1e-6)
    np.testing.assert_allclose(stacked[4], 0.45 * o1 + 0.30 * o2[1] + 0.25 * o2[0], atol=1e-6)
    np.testing.assert_allclose(stacked[5], o2[2], atol=1e-6)
    np.testing.assert_allclose(stacked[6], o2[4], atol=1e-6)
    np.testing.assert_allclose(aux["ulx"], o2[6], atol=1e-6)
    np.testing.assert_allclose(aux["uly"], o2[7], atol=1e-6)
    np.testing.assert_allclose(aux["urx"], o2[8], atol=1e-6)
    np.testing.assert_allclose(aux["ury"], o2[9], atol=1e-6)


def test_d5_to_d6_chain_reuse_equivalence():
    H, W = 260, 120
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    prob = np.zeros((H, W), dtype=np.uint8)
    valley = np.zeros((H, W), dtype=np.uint8)
    in_zone = np.zeros((H, W), dtype=np.uint8)

    # Two vertical curves: one inside zone (x=40), one out-of-zone header (x=90)
    img[20:220, 39:42] = [20, 20, 180]
    prob[20:220, 39:42] = 240
    in_zone[20:220, 30:55] = 245

    img[20:220, 89:92] = [30, 30, 30]
    prob[20:220, 89:92] = 235
    in_zone[20:220, 80:105] = 20

    sc_d5, meta_d5 = p3d.extract_c4b_scored(
        prob, image=img, valley_u8=valley, in_zone_u8=in_zone,
        hi_thr=0.65, lo_thr=0.42, valley_alpha=0.45, min_in_zone=0.0,
    )
    sc_d6_reused = p3d.chains_to_scored_tracks(meta_d5["chains"], min_in_zone=0.45, has_inzone=True)
    sc_d6_fresh, _ = p3d.extract_c4b_scored(
        prob, image=img, valley_u8=valley, in_zone_u8=in_zone,
        hi_thr=0.65, lo_thr=0.42, valley_alpha=0.45, min_in_zone=0.45,
    )

    assert len(sc_d5) == 2
    assert len(sc_d6_reused) == 1
    assert sc_d6_reused == sc_d6_fresh
    xs = [pt[0] for pt in sc_d6_reused[0][2] if pt is not None]
    assert 35 <= np.mean(xs) <= 45


def test_split_b12_cohorts_disjoint_415():
    df = pd.DataFrame({
        "id": [f"w_{i:03d}" for i in range(415)],
        "curves": ["[]" for _ in range(415)],
        "zone": ["[[0,0,100,100]]" for _ in range(415)],
    })
    seen80, fresh200, dev280, holdout135 = p3d.split_b12_cohorts(df, seed=2026)
    assert len(seen80) == 80
    assert len(fresh200) == 200
    assert len(dev280) == 280
    assert len(holdout135) == 135
    assert set(dev280["id"]).isdisjoint(set(holdout135["id"]))
    assert set(dev280["id"]) | set(holdout135["id"]) == set(df["id"])

    ha, hb = p3d.compute_nested_split_ids(
        dev280["id"].tolist(), seen80["id"].tolist(), fresh200["id"].tolist()
    )
    assert len(ha) == 140 and len(hb) == 140
    assert ha.isdisjoint(hb)


def test_parse_args_colab_overrides():
    args = p3d.parse_args([
        "--data-root", "/content/rogii_p3d_data",
        "--v1-weights", "/drive/v1.pt",
        "--v2-weights", "/drive/v2.pt",
        "--out-dir", "/drive/runs/p3d",
        "--tmp-dir", "/content/_tmp",
        "--cpu-workers", "6",
        "--max-inflight", "8",
        "--tile-batch", "6",
        "--limit", "10",
    ])
    assert args.data_root == "/content/rogii_p3d_data"
    assert args.v1_weights == "/drive/v1.pt"
    assert args.v2_weights == "/drive/v2.pt"
    assert args.out_dir == "/drive/runs/p3d"
    assert args.tmp_dir == "/content/_tmp"
    assert args.cpu_workers == 6
    assert args.max_inflight == 8
    assert args.tile_batch == 6
    assert args.limit == 10
