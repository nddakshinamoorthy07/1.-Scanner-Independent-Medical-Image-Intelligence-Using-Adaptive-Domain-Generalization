"""Generate all report figures into figures/ (run after run_experiments.py).

    python make_figures.py
"""
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.manifold import TSNE

from scannerdg.augment import fourier_amplitude_mix, rand_conv, random_scanner
from scannerdg.data import load_dataset
from scannerdg.explain import gradcam
from scannerdg.phantom import make_phantom
from scannerdg.preprocessing import (NyulStandardizer, foreground_mask,
                                     homomorphic_bias_correction, nlm_denoise, raw_normalize)
from scannerdg.scanners import SCANNERS, acquire
from scannerdg.train import ALL_RESULTS, RESULT_LABELS, load_model

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, NEUTRAL = "#257de0", "#f47230", "#c9c9c9"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#eef5fd", "#9cc4f2", "#257de0", "#0d3f7a"])

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11, "axes.titleweight": "bold",
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def ylabel(ax, text):
    ax.set_ylabel(textwrap.fill(text, 18), color=TEXT, fontweight="bold", fontsize=9.5)


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fig_scanner_gallery(data):
    """Same anatomy -> four scanners; raw vs harmonised + histograms."""
    rng = np.random.default_rng(7)
    size = data["images"].shape[-1]
    lab, tex, lesion = make_phantom(rng, size, lesion=True)
    src = np.where(data["domains"] != 3)[0]
    std = NyulStandardizer().fit(data["cleaned"][src], data["fg"][src])
    from scannerdg.preprocessing import dip_clean
    fig, ax = plt.subplots(3, 4, figsize=(11, 8.2), gridspec_kw=dict(height_ratios=[1, 1, 0.6]))
    for j, (k, sc) in enumerate(SCANNERS.items()):
        raw = acquire(lab, tex, sc, np.random.default_rng(100 + j))
        c, m = dip_clean(raw)
        h = std.transform(c, m)
        ax[0, j].imshow(raw, cmap="gray", vmin=0, vmax=255)
        ax[0, j].set_title(f"Scanner {k}" + ("  (unseen)" if k == "D" else ""))
        ax[0, j].set_xlabel(textwrap.fill(sc.description.split(" - ")[1], 30), fontsize=8)
        ax[1, j].imshow(h, cmap="gray", vmin=0, vmax=1.2)
        off(ax[0, j]); off(ax[1, j])
        a = ax[2, j]
        a.hist(raw_normalize(raw)[m], bins=50, range=(0, 1.2), color=NEUTRAL, label="raw (max-scaled)")
        a.hist(h[m], bins=50, range=(0, 1.2), histtype="step", lw=2, color=BLUE, label="harmonised")
        a.set_yticks([]); a.set_xlabel("intensity")
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
    for r, t in ((0, "Raw acquisition"), (1, "After DIP harmonisation")):
        ylabel(ax[r, 0], t)
    ax[2, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("The same brain, four scanners: the domain shift problem", fontweight="bold", y=0.995)
    fig.savefig(FIG / "fig1_scanner_gallery.png"); plt.close(fig)


def fig_dip_pipeline(data):
    i = int(np.where(data["domains"] == 1)[0][np.argmax(data["labels"][data["domains"] == 1])])
    raw = data["images"][i]
    m = foreground_mask(raw)
    den = nlm_denoise(raw)
    corr = homomorphic_bias_correction(den, m); corr[~m] = 0
    bias = np.where(m, (den.astype(float) + 1) / (corr + 1), np.nan)
    src = np.where(data["domains"] != 3)[0]
    std = NyulStandardizer().fit(data["cleaned"][src], data["fg"][src])
    out = std.transform(corr.astype(np.float32), m)
    panels = [(raw, "1. Raw (scanner B)", "gray"), (m, "2. Otsu foreground mask", "gray"),
              (den, "3. Non-local means denoised", "gray"), (bias, "4. Estimated bias field", "viridis"),
              (corr, "5. Bias-corrected", "gray"), (out, "6. Nyul standardised", "gray")]
    fig, ax = plt.subplots(1, 6, figsize=(15, 3))
    for a, (im, t, cm) in zip(ax, panels):
        a.imshow(im, cmap=cm); a.set_title(t, fontsize=9); off(a)
    fig.suptitle("Digital image processing harmonisation pipeline", fontweight="bold", y=1.04)
    fig.savefig(FIG / "fig2_dip_pipeline.png"); plt.close(fig)


def fig_augmentations(data):
    torch.manual_seed(3)
    src = np.where(data["domains"] != 3)[0]
    std = NyulStandardizer().fit(data["cleaned"][src], data["fg"][src])
    idx = np.concatenate([np.where(data["domains"] == d)[0][:4] for d in range(3)])
    x = torch.from_numpy(np.stack([std.transform(data["cleaned"][i], data["fg"][i]) for i in idx]))[:, None]
    msk = torch.from_numpy(data["fg"][idx]).float()[:, None]
    doms = torch.from_numpy(data["domains"][idx])
    rows = [("Harmonised input", x), ("Random scanner simulation", random_scanner(x, msk)),
            ("Random convolution", rand_conv(x, msk)),
            ("Fourier amplitude mix", fourier_amplitude_mix(x, doms, mask=msk))]
    cols = [0, 4, 8, 1, 5]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(8.5, 7.2))
    for r, (name, t) in enumerate(rows):
        for c, k in enumerate(cols):
            ax[r, c].imshow(t[k, 0].numpy(), cmap="gray"); off(ax[r, c])
        ylabel(ax[r, 0], name)
    fig.suptitle("Adaptive scanner-style augmentations (training only)", fontweight="bold")
    fig.savefig(FIG / "fig3_augmentations.png"); plt.close(fig)


def fig_results():
    rows = list(csv.DictReader(open(ROOT / "results" / "results.csv")))
    methods = [m for m in ALL_RESULTS if any(r["method"] == m for r in rows)]
    # only scanners that every method was evaluated on, so the means are comparable
    targets = sorted(t for t in {r["target"] for r in rows}
                     if all(any(r["method"] == m and r["target"] == t for r in rows) for m in methods))
    M = np.array([[np.mean([float(r["test_acc"]) for r in rows if r["method"] == m and r["target"] == t])
                   for t in targets] for m in methods])
    mean = M.mean(1)
    labels = [RESULT_LABELS[m] for m in methods]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    y = np.arange(len(methods))[::-1]
    a1.barh(y, mean, height=0.55, color=BLUE)
    for yi, v in zip(y, mean):
        a1.text(v + 0.01, yi, f"{v:.1%}", va="center", fontsize=9, color=TEXT)
    a1.set_yticks(y, labels); a1.set_xlim(0.4, 1.02)
    a1.axvline(0.5, color=TEXT2, lw=1, ls=":"); a1.text(0.505, y[0] + 0.45, "chance", fontsize=8, color=TEXT2)
    a1.set_xlabel(f"accuracy on the unseen scanner, mean over held-out scanners {', '.join(targets)}")
    a1.set_title("Mean unseen-scanner accuracy", loc="left")
    a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)

    im = a2.imshow(M, cmap=SEQ, vmin=0.5, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a2.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.8 else TEXT)
    a2.set_xticks(range(len(targets)), [f"unseen {t}" for t in targets])
    a2.set_yticks(range(len(methods)), labels)
    a2.set_title("Accuracy per held-out scanner", loc="left")
    for s in a2.spines.values():
        s.set_visible(False)
    a2.tick_params(length=0)
    fig.colorbar(im, ax=a2, fraction=0.04, pad=0.02).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_results.png"); plt.close(fig)


def _features(model, x):
    with torch.no_grad():
        return torch.cat([model.features(x[i:i + 256]) for i in range(0, len(x), 256)]).numpy()


def _inputs(data, std):
    if std is None:
        return torch.from_numpy(np.stack([raw_normalize(im) for im in data["images"]]))[:, None]
    return torch.from_numpy(np.stack([std.transform(c, m) for c, m in zip(data["cleaned"], data["fg"])]))[:, None]


def fig_tsne(data, target="D"):
    rng = np.random.default_rng(0)
    sel = np.concatenate([rng.choice(np.where(data["domains"] == d)[0], 200, replace=False)
                          for d in range(len(data["domain_names"]))])
    names = [str(n) for n in data["domain_names"]]
    fig, ax = plt.subplots(2, len(names), figsize=(12, 6.4))
    for r, method in enumerate(["erm", "adg"]):
        p = ROOT / "models" / f"{method}_target{target}_seed0.pt"
        if not p.exists():
            return
        model, std, _ = load_model(p)
        feats = _features(model, _inputs(data, std)[sel])
        emb = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(feats)
        dom, lab = data["domains"][sel], data["labels"][sel]
        for j, n in enumerate(names):
            a = ax[r, j]
            a.scatter(*emb[dom != j].T, s=6, color=NEUTRAL, lw=0)
            for c, col, cname in ((0, BLUE, "Normal"), (1, ORANGE, "Tumor")):
                pts = emb[(dom == j) & (lab == c)]
                a.scatter(*pts.T, s=12, color=col, edgecolor="white", lw=0.4, label=cname)
            off(a)
            if r == 0:
                a.set_title(f"Scanner {n}" + (" (unseen)" if n == target else ""))
        ylabel(ax[r, 0], "Baseline CNN (ERM)" if method == "erm" else "Proposed ADG")
    ax[0, -1].legend(frameon=False, loc="upper right", fontsize=8, markerscale=1.5)
    fig.suptitle("t-SNE of learned features: each panel highlights one scanner (grey = other scanners)",
                 fontweight="bold")
    fig.savefig(FIG / "fig5_tsne_features.png"); plt.close(fig)


def fig_gradcam(data, target="D"):
    paths = {m: ROOT / "models" / f"{m}_target{target}_seed0.pt" for m in ("erm", "adg")}
    if not all(p.exists() for p in paths.values()):
        return
    loaded = {m: load_model(p) for m, p in paths.items()}
    t = list(map(str, data["domain_names"])).index(target)
    idx = np.where((data["domains"] == t) & (data["labels"] == 1))[0][:5]
    fig, ax = plt.subplots(3, len(idx), figsize=(2.2 * len(idx), 7))
    for c, i in enumerate(idx):
        raw = data["images"][i]
        ax[0, c].imshow(raw, cmap="gray"); ax[0, c].contour(data["lesions"][i], [0.5], colors=[ORANGE], linewidths=1)
        for r, m in enumerate(("erm", "adg"), start=1):
            model, std, _ = loaded[m]
            x = _inputs({"images": raw[None], "cleaned": data["cleaned"][i][None], "fg": data["fg"][i][None]}, std)
            cam, probs = gradcam(model, x)
            ax[r, c].imshow(raw, cmap="gray"); ax[r, c].imshow(cam, cmap="inferno", alpha=0.45)
            ax[r, c].set_title(f"P(tumor) = {probs[1]:.2f}", fontsize=9)
        for r in range(3):
            off(ax[r, c])
    for r, t_ in enumerate(["Unseen scanner D\n(orange = true lesion)", "Baseline CNN", "Proposed ADG"]):
        ylabel(ax[r, 0], t_)
    fig.suptitle("Grad-CAM: where the model looks on an unseen scanner", fontweight="bold")
    fig.savefig(FIG / "fig6_gradcam.png"); plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    data = load_dataset()
    for f in (fig_scanner_gallery, fig_dip_pipeline, fig_augmentations):
        f(data); print("saved", f.__name__)
    if (ROOT / "results" / "results.csv").exists():
        fig_results(); print("saved fig_results")
    fig_tsne(data); print("saved fig_tsne")
    fig_gradcam(data); print("saved fig_gradcam")


if __name__ == "__main__":
    main()
