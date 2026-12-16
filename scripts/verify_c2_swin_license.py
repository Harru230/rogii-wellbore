"""Download & verify MIT/in1k-only pretrained checkpoint for swin_base_patch4_window7_224.ms_in1k and print SHA-256."""
import hashlib
from pathlib import Path
import timm
from timm.models._hub import download_cached_file

name = "swin_base_patch4_window7_224.ms_in1k"
cfg = timm.get_pretrained_cfg(name)
print("model:", name)
print("license:", cfg.license)
print("url:", cfg.url)
print("hf_hub_id:", getattr(cfg, "hf_hub_id", None))
assert str(cfg.license).lower() in ("mit", "apache-2.0", "bsd-3-clause"), f"Disallowed license: {cfg.license}"
assert "in1k" in name and "in22k" not in name and "22k" not in str(cfg.url).lower(), f"Disallowed pretraining: {cfg.url}"

local_path = Path(download_cached_file(cfg.url, check_hash=True, progress=False))
h = hashlib.sha256()
with open(local_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print("cached_path:", local_path)
print("bytes:", local_path.stat().st_size)
print("sha256:", h.hexdigest())

# Verify model actually loads cleanly with pretrained=True & dynamic_img_size=True
m = timm.create_model(name, pretrained=True, features_only=True, in_chans=3, dynamic_img_size=True)
print("loaded_ok params_M:", round(sum(p.numel() for p in m.parameters()) / 1e6, 2))
