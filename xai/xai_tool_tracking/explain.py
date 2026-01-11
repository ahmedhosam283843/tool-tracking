"""Attribution methods (Captum) behind one interface.

``attribute(model, method, inputs, targets)`` returns a tensor shaped like ``inputs``
(batch, channels, length). ``targets`` are always model output indices (0..K-1).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from captum.attr import (GuidedBackprop, IntegratedGradients, KernelShap, LayerAttribution, LayerGradCam, Lime,
                         NoiseTunnel, Saliency)

METHODS = ["Gradient", "Integrated Gradients", "SmoothGrad", "Guided Backprop", "LIME", "Kernel SHAP", "Grad-CAM"]

# LIME and Kernel SHAP fit a surrogate over interpretable features. Treating each of the
# channels x 31 time steps as a feature leaves far too few samples per feature, so they
# work on segments of SEGMENT_STEPS consecutive time steps per channel instead.
SEGMENT_STEPS = 4
SURROGATE_SAMPLES = 200


def gradcam_layer(model: nn.Module) -> nn.Module:
    """Last convolutional stage, whose activations Grad-CAM weights."""
    if hasattr(model, "block4"):  # TCN
        return model.block4
    if hasattr(model, "modules_"):  # InceptionTime
        return model.modules_[-1]
    convs = [m for m in model.modules() if isinstance(m, nn.Conv1d)]
    if not convs:
        raise ValueError(f"Grad-CAM needs a convolutional layer; {type(model).__name__} has none")
    return convs[-1]


def segment_mask(inputs: torch.Tensor, steps: int = SEGMENT_STEPS) -> torch.Tensor:
    """Feature ids (1, C, L): one id per (channel, block of ``steps`` time steps)."""
    _, C, L = inputs.shape
    n_seg = -(-L // steps)
    ids = torch.arange(C, device=inputs.device)[:, None] * n_seg + torch.arange(L, device=inputs.device)[None] // steps
    return ids.unsqueeze(0)


def attribute(model: nn.Module, method: str, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    model.eval()
    inputs = inputs.detach().clone().requires_grad_(True)
    if method == "Gradient":
        return Saliency(model).attribute(inputs, target=targets, abs=False)
    if method == "Integrated Gradients":
        return IntegratedGradients(model).attribute(inputs, target=targets, n_steps=50,
                                                    internal_batch_size=len(inputs))
    if method == "SmoothGrad":
        return NoiseTunnel(Saliency(model)).attribute(inputs, target=targets, nt_type="smoothgrad",
                                                      nt_samples=30, stdevs=0.2, abs=False)
    if method == "Guided Backprop":
        return GuidedBackprop(model).attribute(inputs, target=targets)
    if method in ("LIME", "Kernel SHAP"):
        explainer = Lime(model) if method == "LIME" else KernelShap(model)
        return explainer.attribute(inputs, target=targets, baselines=torch.zeros_like(inputs),
                                   feature_mask=segment_mask(inputs), n_samples=SURROGATE_SAMPLES,
                                   perturbations_per_eval=50)
    if method == "Grad-CAM":
        cam = LayerGradCam(model, gradcam_layer(model)).attribute(inputs, target=targets)  # (B, 1, L')
        cam = LayerAttribution.interpolate(cam, (inputs.shape[-1],), interpolate_mode="linear")
        return cam.expand_as(inputs)  # Grad-CAM is temporal only: same score for every channel
    raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")


def explain_numpy(model, inputs, targets, method: str, **_) -> np.ndarray:
    """NumPy-in/NumPy-out wrapper with the ``explain_func`` signature Quantus expects."""
    device = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(inputs), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.long, device=device)
    return attribute(model, method, x, y).detach().cpu().numpy()
