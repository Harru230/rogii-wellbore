import json
import zipfile

import numpy as np
import pandas as pd

import scripts.kaggle_sub_phase3d_v1v2_c4b as sub3d


class _DummyMetric:
    class ParticipantVisibleError(Exception):
        pass

    @staticmethod
    def _parse_curves(curves_str, err_cls, ctx):
        arr = json.loads(curves_str)
        if not isinstance(arr, list):
            raise err_cls(ctx)
        for c in arr:
            if not isinstance(c, list):
                raise err_cls(ctx)


def test_compute_sub_tile_maps_modes():
    H, W = 10, 14
    rng = np.random.default_rng(11)
    o1 = rng.normal(size=(H, W)).astype(np.float32)
    o1_vf = o1[::-1, :].copy()
    o2 = rng.normal(size=(10, H, W)).astype(np.float32)
    o2_vf = o2[:, ::-1, :].copy()

    m_mix = sub3d.compute_sub_tile_maps(o1, o1_vf, o2, o2_vf, blend_mode="ens_mix", use_valley_sep=True, use_in_zone=True)
    assert m_mix.shape == (3, H, W)
    np.testing.assert_allclose(m_mix[0], 0.45 * o1 + 0.30 * o2[1] + 0.25 * o2[0], atol=1e-6)
    np.testing.assert_allclose(m_mix[1], o2[2], atol=1e-6)
    np.testing.assert_allclose(m_mix[2], o2[4], atol=1e-6)

    m_c15 = sub3d.compute_sub_tile_maps(None, None, o2, o2_vf, blend_mode="v2_c15", use_valley_sep=False, use_in_zone=False)
    assert m_c15.shape == (1, H, W)
    np.testing.assert_allclose(m_c15[0], o2[1], atol=1e-6)
    assert sub3d.blend_uses_v1("ens_mix") is True
    assert sub3d.blend_uses_v1("v2_c15") is False


def test_extract_c4b_curves_sub_and_zip(tmp_path):
    H, W = 260, 120
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    prob = np.zeros((H, W), dtype=np.uint8)
    valley = np.zeros((H, W), dtype=np.uint8)
    in_zone = np.zeros((H, W), dtype=np.uint8)

    img[20:220, 44:47] = [20, 40, 180]
    prob[20:220, 44:47] = 240
    in_zone[20:220, 35:60] = 245

    img[20:220, 94:97] = [30, 30, 30]
    prob[20:220, 94:97] = 235
    in_zone[20:220, 85:110] = 20

    curves = sub3d.extract_c4b_curves_sub(
        prob, image=img, valley_u8=valley, in_zone_u8=in_zone,
        hi_thr=0.63, lo_thr=0.40, min_conf=0.74, valley_alpha=0.45, min_in_zone=0.45, enable_slot_pack=True,
    )
    assert len(curves) == 1
    xs = [pt[0] for pt in curves[0] if pt is not None]
    assert 40 <= np.mean(xs) <= 50

    sample = pd.DataFrame({"id": ["w1", "w2"], "curves": ["[]", "[]"]})
    pred_map = {"w1": json.dumps(curves, separators=(",", ":")), "w2": "[]"}
    zip_p, size_mb, sha = sub3d.build_validated_submission_zip(
        sample, pred_map, _DummyMetric, tmp_path / "submission.csv.zip"
    )
    assert size_mb > 0.0 and len(sha) == 64
    with zipfile.ZipFile(zip_p, "r") as zf:
        assert zf.testzip() is None
        df_read = pd.read_csv(zf.open("submission.csv"))
    assert list(df_read["id"]) == ["w1", "w2"]
    assert len(json.loads(df_read.loc[0, "curves"])) == 1
