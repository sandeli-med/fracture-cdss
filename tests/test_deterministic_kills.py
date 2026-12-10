"""Deterministic replacements for two tests whose verdict depended on chance.

Re-running the mutation campaign in a fresh environment (18 Nov 2026) left M20
alive although the campaign of 9 Nov had killed it. Its only killing test
built an UNSEEDED, untrained network and accepted "the map peaks at 1 OR is
identically zero". The rectified Grad-CAM map of a random network is
identically zero in roughly one draw in four, so the unnormalised map of the
mutant passed whenever both draws came out empty. The kill of M19 rested on the
same kind of draw. A mutation score that depends on the state of a random
number generator is not a measurement.

The tests below use a network whose weights are written by hand, so the
expected map is known exactly and no random number is involved.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.explainability import GradCAM


class HandBuilt(nn.Module):
    """Two feature maps that copy the two input channels, then a linear readout.

    logit = w0 * mean(A0) + w1 * mean(A1), so dlogit/dA_k = w_k / (H * W)
    everywhere and the Grad-CAM map before rectification is
    (w0 * A0 + w1 * A1) / (H * W).
    """

    def __init__(self, w0: float, w1: float):
        super().__init__()
        self.conv = nn.Conv2d(2, 2, kernel_size=1, bias=False)
        self.act = nn.ReLU()
        self.fc = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
            self.fc.weight.copy_(torch.tensor([[w0, w1]]))

    def forward(self, x):
        return self.fc(self.act(self.conv(x)).mean(dim=(2, 3)))


def _left_right(h: int = 8, w: int = 8, left: float = 2.0, right: float = 1.0):
    """Channel 0 is `left` on the left half, channel 1 is `right` on the right half."""
    x = torch.zeros(1, 2, h, w)
    x[0, 0, :, : w // 2] = left
    x[0, 1, :, w // 2:] = right
    return x


def test_gradcam_rectifies_negative_evidence_on_a_hand_built_network():
    """Kills M19, deterministically. With weights (+1, -1) the unrectified map
    is positive on the left half and negative on the right half."""
    net = HandBuilt(1.0, -1.0)
    with GradCAM(net, net.act) as gc:
        cam, _ = gc(_left_right())
        raw = gc.last_raw_cam
    assert float(raw.min()) == 0.0, "negative evidence survived: the ReLU is missing"
    assert np.all(raw[:, 4:] == 0.0) and np.all(raw[:, :4] > 0.0)
    assert np.allclose(raw[:, :4], 2.0 / 64.0)
    assert np.allclose(cam[:, :4], 1.0) and np.allclose(cam[:, 4:], 0.0)


def test_gradcam_normalises_a_non_empty_map_on_a_hand_built_network():
    """Kills M20, deterministically. With weights (+1, +0.5) the rectified map
    is 2/64 on the left and 0.5/64 on the right: not empty, and far from 1."""
    net = HandBuilt(1.0, 0.5)
    with GradCAM(net, net.act) as gc:
        cam, prob = gc(_left_right())
        raw = gc.last_raw_cam
    assert np.allclose(raw[:, :4], 2.0 / 64.0) and np.allclose(raw[:, 4:], 0.5 / 64.0)
    assert 1e-3 < float(raw.max()) < 0.5, "the test is vacuous if the raw map peaks at 0 or 1"
    assert float(cam.max()) == 1.0 and float(cam.min()) == 0.0
    assert np.allclose(cam[:, :4], 1.0) and np.allclose(cam[:, 4:], 0.0)
    assert 0.0 < prob < 1.0
