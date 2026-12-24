"""Compared architectures (torchvision ImageNet weights; the last classification layer is replaced by a 2-way layer).
effb0  EfficientNet-B0       (Tan & Le, 2019)      IMAGENET1K_V1
mnv3l  MobileNetV3-Large     (Howard et al., 2019) IMAGENET1K_V2
r50    ResNet-50             (He et al., 2016)     IMAGENET1K_V2
vgg16  VGG-16                (Simonyan & Zisserman, 2015) IMAGENET1K_V1
"""
import torch.nn as nn
from torchvision import models


def build(arch, n_classes=2, pretrained=True):
    if arch == "effb0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "mnv3l":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    elif arch == "r50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif arch == "vgg16":
        m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    else:
        raise ValueError(arch)
    return m


def head_params(arch, m):
    """Parameters of the newly initialised layer (higher learning rate)."""
    return list((m.fc if arch == "r50" else m.classifier[-1]).parameters())
