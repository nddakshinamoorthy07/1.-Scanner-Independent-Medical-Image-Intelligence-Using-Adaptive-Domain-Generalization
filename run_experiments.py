"""Leave-one-scanner-out (LOSO) benchmark of all methods.

    python run_experiments.py                       # synthetic 4-scanner data
    python run_experiments.py --data data/real      # your own multi-site folder
    python run_experiments.py --epochs 5 --targets D --methods erm adg   # quick run
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from scannerdg.data import load_dataset
from scannerdg.train import ALL_RESULTS, METHODS, RESULT_LABELS, run_fold

ROOT = Path(__file__).resolve().parent


def summarize(rows, out_md):
    targets = sorted({r["target"] for r in rows})
    methods = [m for m in ALL_RESULTS if any(r["method"] == m for r in rows)]
    lines = ["| Method | " + " | ".join(f"Unseen {t}" for t in targets) +
             " | **Mean acc** | Mean AUC | Source-val acc |",
             "|---" * (len(targets) + 4) + "|"]
    for m in methods:
        cells, accs, aucs, vals = [], [], [], []
        for t in targets:
            rs = [r for r in rows if r["method"] == m and r["target"] == t]
            if rs:
                a = np.mean([float(r["test_acc"]) for r in rs])
                accs.append(a); cells.append(f"{a:.3f}")
                aucs += [float(r["test_auc"]) for r in rs]
                vals += [float(r["val_acc"]) for r in rs]
            else:
                cells.append("-")
        lines.append(f"| {RESULT_LABELS[m]} | " + " | ".join(cells) +
                     f" | **{np.mean(accs):.3f}** | {np.mean(aucs):.3f} | {np.mean(vals):.3f} |")
    text = "\n".join(lines)
    Path(out_md).write_text(text + "\n", encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--targets", nargs="+", default=None, help="scanner names to hold out")
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="results")
    ap.add_argument("--resume", action="store_true", help="skip folds already in results.csv")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    data = load_dataset(args.data)
    names = [str(n) for n in data["domain_names"]]
    targets = args.targets or names
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    csv_path = out / "results.csv"
    rows = list(csv.DictReader(open(csv_path))) if args.resume and csv_path.exists() else []
    done = {(r["method"], r["target"], str(r["seed"])) for r in rows}
    for seed in args.seeds:
        for t in targets:
            for m in args.methods:
                if (m, t, str(seed)) in done:
                    print(f"skip {m} / {t} / seed {seed} (already done)")
                    continue
                print(f"\n=== method={m}  held-out scanner={t}  seed={seed} ===", flush=True)
                res, _ = run_fold(data, names.index(t), m, epochs=args.epochs, seed=seed,
                                  out_dir=ROOT / "models")
                rows += res
                with open(csv_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader(); w.writerows(rows)
                summarize(rows, out / "summary.md")
    print("\n" + summarize(rows, out / "summary.md"))
    print(f"\nSaved {csv_path} and {out / 'summary.md'}")


if __name__ == "__main__":
    main()
