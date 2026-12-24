"""Acquisition perturbations for the robustness analysis (applied to real test images at inference only)."""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PERTURBATIONS = ["clean", "blur1", "blur2", "jpeg30", "jpeg10", "dark0.7", "bright1.3", "lowres112"]


def apply(x, name):
    """x: uint8 [H, W, 3] -> uint8 [H, W, 3]"""
    if name == "clean":
        return x
    im = Image.fromarray(x)
    if name.startswith("blur"):
        im = im.filter(ImageFilter.GaussianBlur(radius=float(name[4:])))
    elif name.startswith("jpeg"):
        b = io.BytesIO(); im.save(b, format="JPEG", quality=int(name[4:])); im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    elif name.startswith("dark") or name.startswith("bright"):
        im = ImageEnhance.Brightness(im).enhance(float(name.replace("dark", "").replace("bright", "")))
    elif name.startswith("lowres"):
        s = int(name[6:]); im = im.resize((s, s), Image.BICUBIC).resize(x.shape[:2][::-1], Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def apply_all(X, name):
    return np.stack([apply(x, name) for x in X])
