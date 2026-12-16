"""Verify & pre-cache MIT/Apache-2.0 in1k-only weights for TEST A (convnext_small) and TEST B (resnet34d)."""
import timm

for name in ("convnext_small.fb_in1k", "resnet34d.ra2_in1k"):
    cfg = timm.get_pretrained_cfg(name)
    assert str(cfg.license).lower() in ("mit", "apache-2.0", "bsd-3-clause"), cfg.license
    assert "in1k" in name and "in22k" not in name
    m = timm.create_model(name, pretrained=True)
    print(f"OK {name:30s} | lic={cfg.license} | params={sum(p.numel() for p in m.parameters())/1e6:.1f}M")
