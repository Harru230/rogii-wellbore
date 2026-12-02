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


def test_trace_sub_worker_4tuple_overrides_and_checkpoint(tmp_path):
    H, W = 260, 120
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    prob = np.zeros((H, W), dtype=np.uint8)
    in_zone = np.zeros((H, W), dtype=np.uint8)

    img[20:220, 44:47] = [20, 40, 180]
    prob[20:220, 44:47] = 240
    in_zone[20:220, 35:60] = 245

    img[20:220, 94:97] = [30, 30, 30]
    prob[20:220, 94:97] = 235
    in_zone[20:220, 85:110] = 20

    img_p = tmp_path / "w1.png"
    from PIL import Image
    Image.fromarray(img).save(img_p)

    p_main = tmp_path / "w1_prob_main.npy"
    p_iz = tmp_path / "w1_in_zone_u8.npy"
    np.save(p_main, prob)
    np.save(p_iz, in_zone)

    cfg_no_iz = {
        **sub3d.default_sub_config(),
        "use_valley_sep": False,
        "use_in_zone": False,
        "enable_slot_pack": True,
    }
    wid, cjson, n_c = sub3d._trace_sub_worker(("w1", str(img_p), {"prob_main": str(p_main), "in_zone_u8": str(p_iz)}, cfg_no_iz))
    assert wid == "w1" and n_c == 2
    assert not p_main.exists() and not p_iz.exists()

    ckpt = tmp_path / "preds.jsonl"
    sig1 = sub3d.compute_sub_config_signature(cfg_no_iz, "87af2f3f0000", "c4987bd40000")
    sub3d.append_sub_checkpoint_rows(ckpt, [(wid, cjson, n_c)], sig1)
    pmap, ccnt = sub3d.load_sub_checkpoint(ckpt, sig1)
    assert pmap == {"w1": cjson} and ccnt == {"w1": 2}

    sig2 = sub3d.compute_sub_config_signature({**cfg_no_iz, "sel_conf": 0.78}, "87af2f3f0000", "c4987bd40000")
    pmap2, ccnt2 = sub3d.load_sub_checkpoint(ckpt, sig2)
    assert pmap2 == {} and ccnt2 == {}


def test_sub_parse_args():
    args = sub3d.parse_args([
        "--data-root", "/content/data",
        "--out-zip", "/drive/sub.csv.zip",
        "--checkpoint-jsonl", "/drive/ckpt.jsonl",
        "--blend-mode", "ens_c15",
        "--use-valley-sep", "1",
        "--use-in-zone", "0",
        "--enable-slot-pack", "1",
        "--cpu-workers", "6",
    ])
    assert args.data_root == "/content/data"
    assert args.out_zip == "/drive/sub.csv.zip"
    assert args.checkpoint_jsonl == "/drive/ckpt.jsonl"
    assert args.blend_mode == "ens_c15"
    assert args.use_valley_sep == 1 and args.use_in_zone == 0 and args.enable_slot_pack == 1
    assert args.cpu_workers == 6
