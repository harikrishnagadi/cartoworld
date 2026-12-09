"""Image & video quality metrics for evaluating grounded urban world models."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleVGGPerceptual(nn.Module):
    """Normalized multi-layer VGG-16 perceptual distance (zero external LPIPS package required)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16], feats[16:23]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, imgs_a: List[np.ndarray], imgs_b: List[np.ndarray]) -> float:
        a = torch.from_numpy(np.stack(imgs_a).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(self.mean.device)
        b = torch.from_numpy(np.stack(imgs_b).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(self.mean.device)
        a = (a - self.mean) / self.std
        b = (b - self.mean) / self.std
        dist = 0.0
        for sl in self.slices:
            a, b = sl(a), sl(b)
            an = F.normalize(a, dim=1)
            bn = F.normalize(b, dim=1)
            dist += float(((an - bn) ** 2).sum(dim=1).mean().item())
        return dist / len(self.slices)


def laplacian_var_u8(rgb_u8: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F).var())


def delta_e_lab(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    la = cv2.cvtColor(img_a_u8, cv2.COLOR_RGB2LAB).astype(np.float32).mean(axis=(0, 1))
    lb = cv2.cvtColor(img_b_u8, cv2.COLOR_RGB2LAB).astype(np.float32).mean(axis=(0, 1))
    return float(np.linalg.norm(la - lb))
