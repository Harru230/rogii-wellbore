"""Audit candidate timm in1k-only commercial-clean backbones for C2 DenseFluxEmbNet."""
import timm
import torch

candidates = [
    "swin_base_patch4_window7_224.ms_in1k",
    "swin_small_patch4_window7_224.ms_in1k",
    "swinv2_base_window8_256.ms_in1k",
    "pvt_v2_b3.in1k",
    "pvt_v2_b4.in1k",
    "hrnet_w48.ms_in1k",
    "hrnet_w32.ms_in1k",
    "convnextv2_base.fcmae_ft_in1k",
    "seresnext50_32x4d.racm_in1k",
    "resnet101d.ra2_in1k",
    "regnety_064.ra3_in1k",
    "densenet201.tv_in1k",
]

for name in candidates:
    try:
        cfg = timm.get_pretrained_cfg(name)
        if cfg is None:
            print(f"{name:42s} | NOT FOUND")
            continue
        lic = getattr(cfg, "license", None)
        url = getattr(cfg, "url", None) or getattr(cfg, "hf_hub_id", None)
        # Test arbitrary non-square resolution forward on CPU (small 128x160)
        kw = dict(pretrained=False, features_only=True, in_chans=3)
        if "swin" in name:
            kw["dynamic_img_size"] = True
        m = timm.create_model(name, **kw)
        x = torch.zeros(1, 3, 128, 160)
        feats = m(x)
        shapes = [tuple(f.shape) for f in feats[-4:]]
        chs = m.feature_info.channels()[-4:]
        n_p = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"{name:42s} | lic={str(lic):12s} | params={n_p:5.1f}M | ch={chs} | shapes={shapes} | src={url}")
    except Exception as e:
        print(f"{name:42s} | ERR: {type(e).__name__}: {e}")
