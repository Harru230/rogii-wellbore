"""Unit test for TEST B Visual CNN Verifier."""
import numpy as np
import torch

from src.cnn_verifier import CandidateCNNVerifier, rasterize_curve_mask_in_window, verifier_loss


def test_cnn_verifier_forward_and_raster():
    net = CandidateCNNVerifier(pretrained=False).eval()
    pts = [np.array([[100.0, 1650.0], [120.0, 2200.0], [150.0, 3100.0]], dtype=np.float32)]
    m = rasterize_curve_mask_in_window(pts, y0=1600.0, win_h=1600.0, img_w=1700.0, out_hw=(384, 384))
    assert m.shape == (384, 384) and m.sum() > 20

    x5 = torch.rand(2, 5, 384, 384)
    f1_l, m_l = net(x5)
    assert f1_l.shape == (2,) and m_l.shape == (2,)
    loss, met = verifier_loss(f1_l, m_l, torch.tensor([0.88, 0.12]))
    assert torch.isfinite(loss) and "mae_f1" in met
