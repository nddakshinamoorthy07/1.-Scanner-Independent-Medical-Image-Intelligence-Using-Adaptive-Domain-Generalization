"""Grad-CAM saliency maps (Selvaraju et al., ICCV 2017) for the DGNet classifier."""
import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x, target_class=None):
    """x: [1,1,H,W] tensor. Returns (cam [H,W] in 0..1, probabilities)."""
    model.eval()
    x = x.clone().requires_grad_(False)
    f, fmap = model.features(x, return_map=True)
    fmap.retain_grad()
    logits = model.classifier(f)
    probs = logits.softmax(1)[0].detach().numpy()
    c = int(probs.argmax()) if target_class is None else target_class
    model.zero_grad()
    logits[0, c].backward()
    w = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam.astype(np.float32), probs
