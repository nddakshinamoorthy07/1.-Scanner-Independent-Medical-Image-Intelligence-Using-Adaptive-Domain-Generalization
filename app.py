"""Desktop demo: scanner-independent tumour screening with explanation.

    python app.py

* "Open image..."           classify your own grayscale slice (PNG/JPG)
* "Simulate scanner A-D"    render a new random patient through a chosen scanner
* Model selector            compare the baseline CNN with the proposed ADG model
"""
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk
import matplotlib.cm as cm

from scannerdg.inference import Classifier, read_gray
from scannerdg.phantom import make_phantom
from scannerdg.scanners import SCANNERS, acquire

ROOT = Path(__file__).resolve().parent
VIEW = 256


def to_photo(arr, cmap=None, overlay=None):
    a = np.asarray(arr, float)
    a = (a - np.nanmin(a)) / (np.nanmax(a) - np.nanmin(a) + 1e-8)
    rgb = np.stack([a] * 3, -1)
    if overlay is not None:
        heat = cm.inferno(overlay)[..., :3]
        rgb = 0.55 * rgb + 0.45 * heat
    img = Image.fromarray((rgb * 255).astype(np.uint8)).resize((VIEW, VIEW), Image.NEAREST)
    return ImageTk.PhotoImage(img)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Scanner-Independent Medical Image Intelligence (ADG)")
        self.configure(padx=14, pady=12)
        self.models = sorted((ROOT / "models").glob("*.pt"))
        if not self.models:
            messagebox.showerror("No models", "Run  python run_experiments.py  first to train models.")
            self.destroy(); return
        self.rng = np.random.default_rng()
        self.img = None
        self.clf = None

        top = ttk.Frame(self); top.pack(fill="x")
        ttk.Label(top, text="Model:").pack(side="left")
        names = [p.stem for p in self.models]
        default = "adg_targetD_seed0" if "adg_targetD_seed0" in names else names[0]
        self.model_var = tk.StringVar(value=default)
        box = ttk.Combobox(top, textvariable=self.model_var, values=names, width=26, state="readonly")
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda e: self.load_model())
        ttk.Button(top, text="Open image...", command=self.open_image).pack(side="left", padx=(16, 4))
        for k in SCANNERS:
            ttk.Button(top, text=f"Simulate scanner {k}", command=lambda k=k: self.simulate(k)).pack(side="left", padx=2)
        self.tumor_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="with tumour", variable=self.tumor_var).pack(side="left", padx=8)

        self.info = ttk.Label(self, text="", foreground="#666666")
        self.info.pack(anchor="w", pady=(8, 4))

        panels = ttk.Frame(self); panels.pack()
        self.views = []
        for title in ("Input (as acquired)", "After DIP harmonisation", "Grad-CAM explanation"):
            f = ttk.Frame(panels); f.pack(side="left", padx=6)
            ttk.Label(f, text=title, font=("Segoe UI", 10, "bold")).pack()
            lbl = tk.Label(f, width=VIEW, height=VIEW, bg="#111111"); lbl.pack()
            self.views.append(lbl)

        self.result = ttk.Label(self, text="", font=("Segoe UI", 16, "bold"))
        self.result.pack(pady=(12, 2))
        self.bars = ttk.Frame(self); self.bars.pack()
        self.load_model()
        self.simulate("D")

    def load_model(self):
        path = ROOT / "models" / f"{self.model_var.get()}.pt"
        self.clf = Classifier(path)
        ck = self.clf.ck
        self.info.config(text=f"Model '{ck['method']}' trained on scanners {', '.join(ck['source_domains'])}"
                              f" - scanner {ck['target']} was never seen during training.")
        if self.img is not None:
            self.run()

    def open_image(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if p:
            self.img = read_gray(p)
            self.source = Path(p).name
            self.run()

    def simulate(self, key):
        size = self.clf.size
        lab, tex, _ = make_phantom(self.rng, size, lesion=self.tumor_var.get())
        self.img = acquire(lab, tex, SCANNERS[key], self.rng)
        self.source = f"simulated scanner {key} ({'tumour' if self.tumor_var.get() else 'normal'})"
        self.run()

    def run(self):
        r = self.clf(self.img)
        self._photos = [to_photo(r["resized"]), to_photo(r["harmonized"]),
                        to_photo(r["harmonized"], overlay=r["cam"])]
        for lbl, ph in zip(self.views, self._photos):
            lbl.config(image=ph, width=VIEW, height=VIEW)
        conf = float(r["probs"].max())
        color = "#c0392b" if r["label"].lower().startswith("tumo") else "#1e7b34"
        self.result.config(text=f"{r['label']}  ({conf:.0%} confidence)   - {self.source}", foreground=color)
        for w in self.bars.winfo_children():
            w.destroy()
        for name, p in zip(self.clf.class_names, r["probs"]):
            row = ttk.Frame(self.bars); row.pack(anchor="w")
            ttk.Label(row, text=f"{name:>8s}", width=10).pack(side="left")
            pb = ttk.Progressbar(row, length=300, maximum=1.0, value=float(p)); pb.pack(side="left")
            ttk.Label(row, text=f"{p:.2f}").pack(side="left", padx=6)


if __name__ == "__main__":
    App().mainloop()
