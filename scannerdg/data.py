"""Datasets: synthetic multi-scanner phantoms, or your own multi-site images.

Own data layout (PNG/JPG, any size, converted to grayscale):

    data/real/<scanner_or_site>/<class_name>/*.png

e.g. data/real/hospital1/normal/001.png, data/real/hospital1/tumor/017.png, ...
"""
import os
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import dip_clean
from .scanners import SCANNERS, generate_domain
from .phantom import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def _clean_all(images):
    cleaned, fg = zip(*(dip_clean(im) for im in images))
    return np.stack(cleaned), np.stack(fg)


def build_synthetic(n_per_scanner=800, size=64, force=False, verbose=True):
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / f"synthetic_{size}px_{n_per_scanner}.npz"
    if path.exists() and not force:
        return dict(np.load(path, allow_pickle=True))
    imgs, ys, doms, lesions = [], [], [], []
    for d, key in enumerate(SCANNERS):
        if verbose:
            print(f"  scanner {key}: {SCANNERS[key].description}")
        im, y, m = generate_domain(key, n_per_scanner, size, seed=1000 + d)
        imgs.append(im); ys.append(y); lesions.append(m)
        doms.append(np.full(len(y), d))
    images = np.concatenate(imgs)
    if verbose:
        print("  running DIP cleaning (NLM denoise + homomorphic bias correction)...")
    cleaned, fg = _clean_all(images)
    data = dict(images=images, labels=np.concatenate(ys), domains=np.concatenate(doms),
                lesions=np.concatenate(lesions), cleaned=cleaned, fg=fg,
                domain_names=np.array(list(SCANNERS)), class_names=np.array(CLASS_NAMES))
    np.savez_compressed(path, **data)
    return data


def load_folder(root, size=64, verbose=True):
    root = Path(root)
    cache = root / f"_cache_{size}px.npz"
    if cache.exists():
        return dict(np.load(cache, allow_pickle=True))
    domain_names = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    class_names = sorted({c.name for d in domain_names for c in (root / d).iterdir() if c.is_dir()})
    imgs, ys, doms = [], [], []
    for di, d in enumerate(domain_names):
        for ci, c in enumerate(class_names):
            folder = root / d / c
            if not folder.exists():
                continue
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                    continue
                im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    continue
                imgs.append(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA))
                ys.append(ci); doms.append(di)
        if verbose:
            print(f"  {d}: {sum(1 for x in doms if x == di)} images")
    images = np.stack(imgs).astype(np.uint8)
    cleaned, fg = _clean_all(images)
    data = dict(images=images, labels=np.array(ys), domains=np.array(doms),
                lesions=np.zeros_like(images, bool), cleaned=cleaned, fg=fg,
                domain_names=np.array(domain_names), class_names=np.array(class_names))
    np.savez_compressed(cache, **data)
    return data


def load_dataset(name="synthetic", size=64, n_per_scanner=800):
    if name == "synthetic":
        return build_synthetic(n_per_scanner, size)
    return load_folder(name, size)
