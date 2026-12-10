"""
Grad-CAM (Selvaraju et al., ICCV 2017, doi:10.1109/ICCV.2017.74).

Implementation notes
--------------------
* Hooks capture activations on forward and gradients on backward from the
  last convolutional feature map.
* For a single-logit binary head, the scalar backpropagated is the logit
  itself. Backpropagating the sigmoid probability instead would attenuate
  gradients wherever the model is confident (sigmoid saturation), producing
  misleadingly flat maps.
* Grad-CAM is an explanation of the MODEL, not a fracture localiser. Overlap
  with a radiologist's annotation is a plausibility check, never evidence of
  clinical correctness.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def disable_inplace_activations(model: torch.nn.Module) -> int:
    """Set inplace=False on every activation. Required for backward hooks.

    Returns the number of modules changed. Purely a memory/aliasing change:
    the forward function computed is identical.
    """
    changed = 0
    for m in model.modules():
        if getattr(m, "inplace", False):
            m.inplace = False
            changed += 1
    return changed


class GradCAM:
    """Gradient-weighted Class Activation Mapping for a single-logit model."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        # torchvision backbones use inplace=True activations. A full backward
        # hook returns a view, and an in-place op on that view makes autograd
        # raise. Disabling in-place ops is mathematically a no-op; it only
        # costs a little memory.
        disable_inplace_activations(model)
        self.model = model.eval()
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self.last_raw_cam = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inp, out):
        self._activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """Return (H x W heatmap in [0,1], predicted probability)."""
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.size(0) != 1:
            raise ValueError("GradCAM expects a single image")

        self.model.zero_grad(set_to_none=True)
        logit = self.model(x)
        score = logit.squeeze()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("hooks captured nothing; check the target layer")

        # Channel importance = GAP of gradients (Eq. 1 of the paper)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        # Retained for verification: the post-ReLU, pre-normalisation map must
        # be non-negative. Tests assert this to catch a dropped ReLU.
        self.last_raw_cam = cam.detach().squeeze().cpu().numpy()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        rng = cam.max() - cam.min()
        cam = (cam - cam.min()) / rng if rng > 1e-12 else np.zeros_like(cam)
        prob = float(torch.sigmoid(logit).squeeze().item())
        return cam, prob

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a jet-coloured CAM over a grayscale/RGB image in [0,1]."""
    import matplotlib.cm as cm

    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    heat = cm.jet(cam)[..., :3]
    out = (1 - alpha) * image + alpha * heat
    return np.clip(out, 0, 1)


def select_representative_cases(y_true, y_prob, threshold: float) -> dict[str, int | None]:
    """Pick the most confident TP/TN and the worst FP/FN for the figure panel.

    Selecting the *worst* errors (not random ones) is deliberate: failure modes
    are what a reader needs to see.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= threshold).astype(int)

    def pick(mask, by, best):
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        vals = by[idx]
        return int(idx[np.argmax(vals) if best else np.argmin(vals)])

    return {
        "true_positive":  pick((y_true == 1) & (pred == 1), y_prob, True),
        "true_negative":  pick((y_true == 0) & (pred == 0), y_prob, False),
        "false_positive": pick((y_true == 0) & (pred == 1), y_prob, True),
        "false_negative": pick((y_true == 1) & (pred == 0), y_prob, False),
    }
