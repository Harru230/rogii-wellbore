"""Benchmark commercial-clean in1k-only diverse backbones for C2 DenseFluxEmbNet on A6000 (bf16 train + T4 fp16 infer)."""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dense_flux_emb import build_dense_flux_emb_net

CANDIDATES = [
    "swinv2_base_window8_256.ms_in1k",
    "swin_base_patch4_window7_224.ms_in1k",
    "hrnet_w48.ms_in1k",
    "pvt_v2_b4.in1k",
]


def bench_one(backbone: str, device: str = "cuda:0") -> None:
    dev = torch.device(device)
    _ = torch.zeros(1, device=dev)
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        net = build_dense_flux_emb_net(backbone=backbone, pretrained=False, grad_checkpointing=True).to(dev)
        n_params = sum(p.numel() for p in net.parameters()) / 1e6

        # 1) Train step (1728 x 1728, bf16)
        net.train()
        x = torch.randn(1, 8, 1728, 1728, device=device)
        # warmup
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
            loss = out["fg_logit"].mean() + out["flux_xy"].mean() + out["emb_16"].mean() + out["mult2_logit"].mean()
        loss.backward()
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
                loss = out["fg_logit"].mean() + out["flux_xy"].mean() + out["emb_16"].mean() + out["mult2_logit"].mean()
            loss.backward()
            net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt_train = (time.time() - t0) / 3.0
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)

        # 2) T4 fp16 inference check (1728 x 1728 AND wide 1728 x 3680)
        net.eval()
        nan_flag = False
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            t1 = time.time()
            o1 = net(x)
            torch.cuda.synchronize()
            dt_inf = time.time() - t1
            for k, v in o1.items():
                if not torch.isfinite(v).all():
                    nan_flag = True
            xw = torch.randn(1, 8, 1728, 3680, device=device)
            ow = net(xw)
            for k, v in ow.items():
                if not torch.isfinite(v).all():
                    nan_flag = True
            del xw, ow, o1

        print(
            f"OK  {backbone:38s} | params={n_params:5.1f}M | train={dt_train*1000:6.0f}ms | inf_fp16={dt_inf*1000:5.0f}ms | peak={peak_gb:5.2f}GB | fp16_nan={nan_flag}",
            flush=True,
        )
        del net, x, out, loss
    except Exception as e:
        print(f"ERR {backbone:38s} | {type(e).__name__}: {e}", flush=True)
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    for bb in CANDIDATES:
        bench_one(bb)
