"""Classify image files with a trained model.

    python predict.py path/to/slice.png [more.png ...] [--model models/adg_targetD_seed0.pt]
"""
import argparse
from pathlib import Path

from scannerdg.inference import Classifier, read_gray

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default=str(ROOT / "models" / "adg_targetD_seed0.pt"))
    args = ap.parse_args()
    clf = Classifier(args.model)
    print(f"model: {Path(args.model).name}  (trained on scanners {clf.ck['source_domains']})")
    for p in args.images:
        r = clf(read_gray(p))
        conf = " ".join(f"{n}={v:.2f}" for n, v in zip(clf.class_names, r["probs"]))
        print(f"{p}: {r['label']}   [{conf}]")


if __name__ == "__main__":
    main()
