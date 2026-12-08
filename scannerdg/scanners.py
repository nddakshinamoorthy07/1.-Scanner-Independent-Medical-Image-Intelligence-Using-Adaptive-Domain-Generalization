"""Physics-inspired MRI scanner forward models.

Each scanner turns the same anatomy into a different image through:
  1. tissue contrast weighting  (field strength / sequence / vendor)
  2. intensity transfer curve   (gamma, sigmoid windowing, gain, offset)
  3. point-spread function blur (coil / reconstruction filter)
  4. acquisition resolution     (k-space matrix size, Gibbs ringing)
  5. bias field                 (coil sensitivity, B1 inhomogeneity)
  6. Rician noise               (magnitude MRI noise model)
  7. hardware artefacts         (RF stripe interference)
  8. 8-bit quantisation         (export to PNG / PACS viewer)
"""
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi

from .phantom import make_phantom


@dataclass
class ScannerProfile:
    name: str
    description: str
    # mean intensity for each tissue label:
    #        bg   scalp skull csf   gm    wm    edema tumor necrosis
    tissue: list = field(default_factory=lambda:
                         [0.0, 0.65, 0.12, 0.10, 0.55, 0.45, 0.72, 0.88, 0.30])
    texture_amp: float = 0.03
    gamma: float = 1.0
    sigmoid: float = 0.0          # 0 = linear, >0 = sigmoid windowing steepness
    psf_sigma: float = 0.5
    downsample: float = 1.0       # >1 = coarser acquisition matrix
    gibbs: float = 0.0            # fraction of k-space truncated (ringing)
    bias_amp: float = 0.1
    bias_angle: float | None = None   # preferred bias direction (rad), None = random
    noise: float = 0.02
    stripes: float = 0.0
    gain: float = 1.0
    offset: float = 0.0


SCANNERS = {
    "A": ScannerProfile(
        "A", "Site A - 3T, modern 32-ch coil, high SNR"),
    "B": ScannerProfile(
        "B", "Site B - 1.5T, low SNR, strong coil bias, flat contrast",
        tissue=[0.0, 0.60, 0.15, 0.14, 0.50, 0.44, 0.64, 0.78, 0.33],
        gamma=0.65, psf_sigma=1.0, bias_amp=0.35, noise=0.05,
        gain=0.85, offset=0.04),
    "C": ScannerProfile(
        "C", "Site C - legacy 1.5T, low-res matrix, Gibbs ringing",
        tissue=[0.0, 0.70, 0.10, 0.08, 0.58, 0.44, 0.74, 0.90, 0.28],
        gamma=1.6, sigmoid=5.0, psf_sigma=0.7, downsample=2.0, gibbs=0.35,
        bias_amp=0.2, noise=0.035, gain=1.0),
    "D": ScannerProfile(
        "D", "Site D - 3T other vendor, inverted GM/WM contrast, RF stripes",
        tissue=[0.0, 0.80, 0.08, 0.20, 0.40, 0.58, 0.76, 0.93, 0.24],
        gamma=1.2, sigmoid=6.0, psf_sigma=0.6, bias_amp=0.35, bias_angle=2.3,
        noise=0.06, stripes=0.03, gain=1.15, offset=-0.03),
}


def bias_field(rng, size, amp, angle=None):
    yy, xx = np.mgrid[0:size, 0:size] / size - 0.5
    a = rng.uniform(0, 2 * np.pi) if angle is None else angle + rng.uniform(-0.3, 0.3)
    lin = np.cos(a) * xx + np.sin(a) * yy
    smooth = ndi.gaussian_filter(rng.standard_normal((size, size)), size / 4)
    smooth /= np.abs(smooth).max() + 1e-8
    f = 1.0 + amp * (1.6 * lin + 0.4 * smooth)
    return np.clip(f, 0.3, 2.0)


def gibbs_truncate(img, frac):
    """Zero the outer `frac` of k-space -> ringing near sharp edges."""
    F = np.fft.fftshift(np.fft.fft2(img))
    h, w = img.shape
    ky, kx = np.ogrid[-h // 2:h - h // 2, -w // 2:w - w // 2]
    keep = (np.abs(ky) < (1 - frac) * h / 2) & (np.abs(kx) < (1 - frac) * w / 2)
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * keep)))


def acquire(labels, texture, scanner: ScannerProfile, rng):
    """Render a phantom through a scanner. Returns uint8 image."""
    size = labels.shape[0]
    tissue = np.asarray(scanner.tissue, np.float32)
    tissue = tissue * (1 + rng.normal(0, 0.03, tissue.shape))   # per-exam jitter
    img = tissue[labels]
    img = img + scanner.texture_amp * texture * (labels > 0)

    # Intensity transfer curve
    img = np.clip(img, 0, None) ** scanner.gamma
    if scanner.sigmoid > 0:
        s = scanner.sigmoid
        img = (1 / (1 + np.exp(-s * (img - 0.5))) - 1 / (1 + np.exp(s * 0.5)))
        img /= (1 / (1 + np.exp(-s * 0.5)) - 1 / (1 + np.exp(s * 0.5)))

    img = ndi.gaussian_filter(img, scanner.psf_sigma)
    if scanner.downsample > 1:
        small = ndi.zoom(img, 1 / scanner.downsample, order=1)
        img = ndi.zoom(small, size / small.shape[0], order=3)[:size, :size]
    if scanner.gibbs > 0:
        img = gibbs_truncate(img, scanner.gibbs)

    img = img * bias_field(rng, size, scanner.bias_amp, scanner.bias_angle)

    # Rician noise: magnitude of complex signal with Gaussian noise
    n1 = rng.normal(0, scanner.noise, img.shape)
    n2 = rng.normal(0, scanner.noise, img.shape)
    img = np.sqrt((img + n1) ** 2 + n2 ** 2)

    if scanner.stripes > 0:
        yy = np.arange(size)[:, None]
        img = img + scanner.stripes * np.sin(2 * np.pi * yy / rng.uniform(5, 8))

    img = scanner.gain * img + scanner.offset
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def generate_domain(scanner_key, n, size=96, seed=0, tumor_frac=0.5):
    """Generate n images from one scanner: returns images, labels, lesion masks."""
    rng = np.random.default_rng(seed)
    sc = SCANNERS[scanner_key]
    imgs = np.zeros((n, size, size), np.uint8)
    ys = (np.arange(n) < int(round(n * tumor_frac))).astype(np.int64)
    rng.shuffle(ys)
    masks = np.zeros((n, size, size), bool)
    for i in range(n):
        lab, tex, m = make_phantom(rng, size, lesion=bool(ys[i]))
        imgs[i] = acquire(lab, tex, sc, rng)
        masks[i] = m
    return imgs, ys, masks
