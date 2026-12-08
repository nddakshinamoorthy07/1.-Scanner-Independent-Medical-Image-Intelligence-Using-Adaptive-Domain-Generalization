"""Single-image inference used by predict.py and the desktop app."""
import cv2
import numpy as np
import torch

from .explain import gradcam
from .preprocessing import harmonize_one, raw_normalize
from .train import load_model


class Classifier:
    def __init__(self, ckpt_path):
        self.model, self.std, self.ck = load_model(ckpt_path)
        self.size = self.ck["size"]
        self.class_names = self.ck["class_names"]

    def preprocess(self, img):
        """img: grayscale uint8 array of any size -> (model input [H,W], resized uint8)."""
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = harmonize_one(img, self.std) if self.std is not None else raw_normalize(img)
        return x, img

    def __call__(self, img):
        x, small = self.preprocess(img)
        cam, probs = gradcam(self.model, torch.from_numpy(x)[None, None])
        return dict(probs=probs, label=self.class_names[int(probs.argmax())],
                    harmonized=x, resized=small, cam=cam)


def read_gray(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img
