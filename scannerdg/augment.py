"""Adaptive scanner-style augmentations (applied on-the-fly to mini-batches).

* Random scanner simulation  - random gamma, smooth non-monotone intensity
                               remapping (contrast swaps), bias field, blur, noise
* Random convolution (RandConv, Xu et al. ICLR 2021) - random local texture filters
* Fourier amplitude mixing (FACT/FDA style) - swap low-frequency amplitude
  spectra between images from different source scanners while keeping phase
  (= anatomy / structure)

All functions take/return float tensors of shape [B, 1, H, W].
"""
import math
import torch
import torch.nn.functional as F


def _gauss_kernel(sigma, device):
    r = max(1, int(math.ceil(2.5 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(x, sigma):
    if sigma <= 0.05:
        return x
    k = _gauss_kernel(sigma, x.device)
    r = (len(k) - 1) // 2
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def random_intensity_remap(x, p_nonmono=0.5):
    """Random smooth lookup table. Non-monotone curves mimic tissue contrast swaps."""
    B = x.shape[0]
    out = torch.empty_like(x)
    for i in range(B):
        xi = x[i]
        lo, hi = torch.quantile(xi, 0.01), torch.quantile(xi, 0.99)
        t = ((xi - lo) / (hi - lo + 1e-6)).clamp(0, 1)
        if torch.rand(1).item() < p_nonmono:
            # random control points, cubic-ish via interpolation
            n = 6
            ctrl = torch.sort(torch.rand(n))[0]
            ctrl = 0.6 * ctrl + 0.4 * torch.rand(n)      # partly unsorted -> non-monotone
            ctrl[0], ctrl[-1] = 0.0, ctrl[-1].clamp(min=0.6)
            pos = t * (n - 1)
            i0 = pos.floor().long().clamp(0, n - 2)
            w = pos - i0
            w = w * w * (3 - 2 * w)                     # smoothstep
            t = ctrl[i0] * (1 - w) + ctrl[i0 + 1] * w
        g = math.exp(torch.empty(1).uniform_(-0.7, 0.7).item())
        out[i] = t.clamp(min=0) ** g
    return out


def random_bias(x, amp=0.4):
    B, _, H, W = x.shape
    coarse = torch.randn(B, 1, 3, 3, device=x.device) * amp / 2
    field = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=True)
    return x * torch.exp(field)


def random_scanner(x, mask):
    """Physics-inspired random scanner simulation."""
    x = random_intensity_remap(x)
    x = gaussian_blur(x, float(torch.empty(1).uniform_(0, 1.3)))
    x = random_bias(x, amp=float(torch.empty(1).uniform_(0, 0.6)))
    sigma = float(torch.empty(1).uniform_(0, 0.08))
    n1, n2 = torch.randn_like(x) * sigma, torch.randn_like(x) * sigma
    x = torch.sqrt((x + n1) ** 2 + n2 ** 2)              # Rician
    return x * mask


def rand_conv(x, mask, kernel_sizes=(1, 3, 5, 7), mix=True):
    k = kernel_sizes[torch.randint(len(kernel_sizes), (1,)).item()]
    w = torch.randn(1, 1, k, k, device=x.device) / math.sqrt(k * k)
    y = F.conv2d(x, w, padding=k // 2)
    # rescale to the input's range per sample
    y = (y - y.mean((2, 3), keepdim=True)) / (y.std((2, 3), keepdim=True) + 1e-6)
    y = y * x.std((2, 3), keepdim=True) + x.mean((2, 3), keepdim=True)
    if mix:
        a = torch.rand(x.shape[0], 1, 1, 1, device=x.device)
        y = a * x + (1 - a) * y
    return y * mask


def fourier_amplitude_mix(x, domains, beta=0.15, mask=None):
    """Swap low-frequency amplitude with an image from a *different* source domain."""
    B = x.shape[0]
    perm = torch.randperm(B)
    # try to pair with a different domain
    for _ in range(3):
        same = domains[perm] == domains
        if not same.any():
            break
        perm[same] = perm[same][torch.randperm(int(same.sum()))]
    Fx = torch.fft.fft2(x)
    amp, pha = Fx.abs(), Fx.angle()
    amp_s = torch.fft.fftshift(amp, dim=(-2, -1))
    amp_t = amp_s[perm]
    H, W = x.shape[-2:]
    b = max(1, int(min(H, W) * beta))
    cy, cx = H // 2, W // 2
    lam = torch.rand(B, 1, 1, 1, device=x.device)
    mixed = amp_s.clone()
    win = (slice(None), slice(None), slice(cy - b, cy + b), slice(cx - b, cx + b))
    mixed[win] = lam * amp_t[win] + (1 - lam) * amp_s[win]
    amp_m = torch.fft.ifftshift(mixed, dim=(-2, -1))
    y = torch.fft.ifft2(amp_m * torch.exp(1j * pha)).real
    return y if mask is None else y * mask


def adaptive_augment(x, domains, mask, p=0.8):
    """Apply one randomly chosen augmentation per batch (or none with prob 1-p)."""
    r = torch.rand(1).item()
    if r > p:
        return x
    choice = torch.randint(3, (1,)).item()
    if choice == 0:
        return random_scanner(x, mask)
    if choice == 1:
        return rand_conv(x, mask)
    return fourier_amplitude_mix(x, domains, mask=mask)
