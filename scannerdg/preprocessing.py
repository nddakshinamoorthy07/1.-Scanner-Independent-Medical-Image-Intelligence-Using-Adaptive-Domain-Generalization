"""Classical digital image processing harmonisation pipeline.

  raw uint8 slice
    -> foreground mask          (Gaussian smoothing + Otsu + morphology + hole fill)
    -> noise estimate + NLM     (Immerkaer noise estimate, non-local means denoising)
    -> bias-field correction    (homomorphic filtering with normalised convolution)
    -> histogram standardisation(Nyul-Udupa piecewise-linear landmark matching)

The Nyul standard scale is learned from source scanners only; every new image
(from any scanner) is mapped onto it using its own landmarks, so the step adapts
to each unseen scanner without needing its labels.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi

LANDMARKS = np.array([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99], float)


def foreground_mask(img_u8):
    blur = cv2.GaussianBlur(img_u8, (5, 5), 1.5)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu splits bright tissue from dark tissue too; half of it separates head from air
    m = blur > 0.5 * otsu
    m = ndi.binary_closing(m, iterations=2)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    return m


def estimate_noise(img):
    """Immerkaer (1996) fast noise variance estimation."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)
    h, w = img.shape
    conv = ndi.convolve(img.astype(float), k)
    return np.sqrt(np.pi / 2) * np.abs(conv).sum() / (6 * (w - 2) * (h - 2))


def nlm_denoise(img_u8):
    sigma = estimate_noise(img_u8)
    h = float(np.clip(0.9 * sigma, 2, 25))
    return cv2.fastNlMeansDenoising(img_u8, None, h=h, templateWindowSize=5,
                                    searchWindowSize=13)


def homomorphic_bias_correction(img, mask, sigma=None):
    """Remove multiplicative low-frequency bias: I = B * I_true -> log I = log B + log I_true."""
    sigma = sigma or img.shape[0] / 6
    m = mask.astype(float)
    logi = np.log(img.astype(float) + 1.0) * m
    num = ndi.gaussian_filter(logi, sigma)
    den = ndi.gaussian_filter(m, sigma) + 1e-6
    low = num / den
    ref = logi[mask].mean()
    out = np.exp(np.log(img.astype(float) + 1.0) - (low - ref) * m) - 1.0
    return np.clip(out, 0, None)


def dip_clean(img_u8):
    """Denoise + bias-correct. Returns (float image, mask). Scanner-agnostic."""
    mask = foreground_mask(img_u8)
    den = nlm_denoise(img_u8)
    corr = homomorphic_bias_correction(den, mask)
    corr[~mask] = 0
    return corr.astype(np.float32), mask


class NyulStandardizer:
    """Nyul & Udupa (1999) histogram standardisation."""

    def __init__(self, standard=None):
        self.standard = None if standard is None else np.asarray(standard, float)

    @staticmethod
    def _landmarks(img, mask):
        return np.percentile(img[mask], LANDMARKS)

    def fit(self, imgs, masks):
        maps = []
        for im, m in zip(imgs, masks):
            p = self._landmarks(im, m)
            maps.append((p - p[0]) / (p[-1] - p[0] + 1e-8))
        self.standard = np.mean(maps, axis=0)
        return self

    def transform(self, img, mask):
        p = self._landmarks(img, mask)
        p = np.maximum.accumulate(p + np.arange(len(p)) * 1e-6)  # strictly increasing
        s = self.standard
        out = np.interp(img, p, s)
        lo, hi = img < p[0], img > p[-1]
        out[lo] = s[0] + (img[lo] - p[0]) * (s[1] - s[0]) / (p[1] - p[0] + 1e-8)
        out[hi] = s[-1] + (img[hi] - p[-1]) * (s[-1] - s[-2]) / (p[-1] - p[-2] + 1e-8)
        out[~mask] = 0
        return np.clip(out, -0.5, 1.5).astype(np.float32)


def raw_normalize(img_u8):
    """Naive baseline: per-image max scaling, no harmonisation."""
    x = img_u8.astype(np.float32)
    return x / (x.max() + 1e-6)


def harmonize_all(imgs_u8, source_idx):
    """Clean every image, fit Nyul on source images only, standardise all."""
    cleaned, masks = zip(*(dip_clean(im) for im in imgs_u8))
    std = NyulStandardizer().fit([cleaned[i] for i in source_idx],
                                 [masks[i] for i in source_idx])
    out = np.stack([std.transform(c, m) for c, m in zip(cleaned, masks)])
    return out, std


def harmonize_one(img_u8, standardizer):
    c, m = dip_clean(img_u8)
    return standardizer.transform(c, m)
