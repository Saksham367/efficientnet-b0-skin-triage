"""Shared paths and constants for Paper 05 (EfficientNet-B0 and other compact/large CNNs for eczema vs psoriasis
triage in consumer photographs; accuracy-efficiency trade-off measured on a laptop CPU; external test on
Fitzpatrick17k)."""
import os
import random

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.path.dirname(CODE_DIR)
WORKSPACE = os.path.dirname(PAPER_DIR)
SCIN_DIR = os.path.join(WORKSPACE, "_PUBLIC_DATA_CACHE", "scin")
FITZ_DIR = os.path.join(WORKSPACE, "_PUBLIC_DATA_CACHE", "fitzpatrick17k")
DERIVED = os.path.join(PAPER_DIR, "04_EXPERIMENTS", "DERIVED_DATA")
MODELS_DIR = os.path.join(PAPER_DIR, "04_EXPERIMENTS", "MODELS")
RAW_RESULTS = os.path.join(PAPER_DIR, "05_RESULTS", "RAW_RESULTS")
VERIFIED = os.path.join(PAPER_DIR, "05_RESULTS", "VERIFIED_RESULTS")
STATS = os.path.join(PAPER_DIR, "05_RESULTS", "STATISTICS")
TABLES = os.path.join(PAPER_DIR, "05_RESULTS", "TABLES")
FIGURES = os.path.join(PAPER_DIR, "06_FIGURES")
for _d in (DERIVED, MODELS_DIR, RAW_RESULTS, VERIFIED, STATS, TABLES):
    os.makedirs(_d, exist_ok=True)

CLASSES = ["Eczema", "Psoriasis"]           # label 1 = psoriasis (positive class)
FITZ_MAP = {"eczema": 0, "psoriasis": 1}
MIN_WEIGHT = 0.0    # untied top weighted dermatologist label (no minimum share)
IMG = 224
N_FOLDS = 5
ARCHS = ["effb0", "mnv3l", "r50", "vgg16"]
ARCH_LABEL = {"effb0": "EfficientNet-B0", "mnv3l": "MobileNetV3-Large", "r50": "ResNet-50", "vgg16": "VGG-16"}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def device():
    import torch
    return torch.device("xpu") if hasattr(torch, "xpu") and torch.xpu.is_available() else torch.device("cpu")
