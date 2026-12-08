"""Anatomical brain-slice phantoms (scanner-independent ground truth).

A phantom is a *tissue label map* plus a fine texture field. It contains no
scanner information at all; scanners (see scanners.py) turn it into an image.
This separation lets us show the same patient anatomy as seen by different
scanners, which is the core of the domain-shift problem.
"""
import numpy as np
from scipy import ndimage as ndi

# Tissue label ids
BG, SCALP, SKULL, CSF, GM, WM, EDEMA, TUMOR, NECROSIS = range(9)
TISSUE_NAMES = ["background", "scalp", "skull", "csf", "gray matter",
                "white matter", "edema", "tumor", "necrosis"]
CLASS_NAMES = ["Normal", "Tumor"]


def smooth_noise(rng, shape, sigma, amp=1.0):
    n = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return amp * n / (n.std() + 1e-8)


def make_phantom(rng, size=96, lesion=False):
    """Return (labels uint8 [H,W], texture float32 [H,W], lesion_mask bool)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = size / 2 + rng.uniform(-3, 3)
    cx = size / 2 + rng.uniform(-3, 3)
    ay = size * rng.uniform(0.40, 0.46)
    ax = size * rng.uniform(0.32, 0.38)
    th = rng.uniform(-0.25, 0.25)
    y, x = yy - cy, xx - cx
    yr = y * np.cos(th) - x * np.sin(th)
    xr = y * np.sin(th) + x * np.cos(th)
    ang = np.arctan2(yr, xr)
    wob = (1 + 0.02 * np.sin(3 * ang + rng.uniform(0, 2 * np.pi))
           + 0.015 * np.sin(5 * ang + rng.uniform(0, 2 * np.pi)))
    r = np.sqrt((yr / ay) ** 2 + (xr / ax) ** 2) / wob

    labels = np.zeros((size, size), np.uint8)
    labels[r < 1.00] = SCALP
    labels[r < 0.93] = SKULL
    labels[r < 0.87] = CSF
    sulci = smooth_noise(rng, (size, size), 1.6, 0.035)
    labels[r + sulci < 0.84] = GM
    labels[r + 0.6 * sulci < rng.uniform(0.66, 0.72)] = WM

    # Lateral ventricles
    for s in (-1, 1):
        vy = cy + rng.uniform(-5, 2)
        vx = cx + s * size * rng.uniform(0.05, 0.08)
        vay = size * rng.uniform(0.09, 0.16)
        vax = size * rng.uniform(0.025, 0.05)
        labels[((yy - vy) / vay) ** 2 + ((xx - vx) / vax) ** 2 < 1] = CSF

    # Small bright vessel-like "mimics" appear in BOTH classes so that
    # "any bright dot" is not a shortcut for the tumor class.
    texture = smooth_noise(rng, (size, size), 1.2, 1.0).astype(np.float32)
    for _ in range(rng.integers(0, 4)):
        inside = np.argwhere(np.isin(labels, [GM, WM]))
        py, px = inside[rng.integers(len(inside))]
        texture += 3.0 * np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2 * 0.8 ** 2))

    lesion_mask = np.zeros((size, size), bool)
    if lesion:
        brain = np.isin(labels, [GM, WM])
        coords = np.argwhere(ndi.binary_erosion(brain, iterations=max(3, size // 16)))
        ly, lx = coords[rng.integers(len(coords))]
        rad = rng.uniform(3.0, 8.5) * size / 96
        d = np.sqrt((yy - ly) ** 2 + (xx - lx) ** 2)
        irr = smooth_noise(rng, (size, size), 2.5, 0.25 * rad)
        core = (d + irr < rad) & (r < 0.84)
        edema = (d + irr < rad * rng.uniform(1.3, 2.0)) & brain & ~core
        labels[edema] = EDEMA
        labels[core] = TUMOR
        if rad > 5.5 * size / 96 and rng.random() < 0.5:
            labels[core & (d < rad * 0.45)] = NECROSIS
        lesion_mask = core | edema
    return labels, texture, lesion_mask
