"""SegFormer-based dynamic-agent masking for clean static visual episodic memory."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Cityscapes dynamic classes ONLY: person, rider, car, truck, bus, train, motorcycle, bicycle.
# Static street furniture (poles=5, traffic_light=6, traffic_sign=7, vegetation=8) is preserved!
DYN_CITYSCAPES_IDS: Tuple[int, ...] = (11, 12, 13, 14, 15, 16, 17, 18)

# 5-class static urban layout mapping for structural mIoU evaluation:
# 0=road, 1=sidewalk, 2=building/wall/fence, 3=vegetation/terrain, 4=sky, 255=ignore (dynamic/poles)
CS_TO_LAYOUT5 = np.array(
    [0, 1, 2, 2, 2, 255, 255, 255, 3, 3, 4, 255, 255, 255, 255, 255, 255, 255, 255],
    dtype=np.uint8,
)


class SegFormerDynamicMasker:
    """Runs Cityscapes SegFormer-B2 to mask transient vehicles/pedestrians from reference memory."""

    def __init__(self, model_id: str = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024", dtype=torch.bfloat16):
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self.dtype = dtype
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id).to("cpu", dtype).eval()
        self.model.requires_grad_(False)

    def to(self, device: str) -> "SegFormerDynamicMasker":
        self.model.to(device, self.dtype)
        return self

    @torch.no_grad()
    def predict_classes(self, imgs_u8: List[np.ndarray], H: int, W: int) -> np.ndarray:
        dev = next(self.model.parameters()).device
        inp = self.processor(images=[Image.fromarray(im) for im in imgs_u8], return_tensors="pt")
        logits = self.model(pixel_values=inp["pixel_values"].to(dev, self.dtype)).logits.float()
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits.argmax(dim=1).cpu().numpy().astype(np.uint8)

    @torch.no_grad()
    def dynamic_masks(self, imgs_u8: List[np.ndarray], dilate_px: int = 11) -> List[np.ndarray]:
        H, W = imgs_u8[0].shape[:2]
        pred = self.predict_classes(imgs_u8, H, W)
        kern = np.ones((dilate_px, dilate_px), np.uint8)
        return [cv2.dilate(np.isin(pm, DYN_CITYSCAPES_IDS).astype(np.uint8), kern, iterations=1) for pm in pred]

    @torch.no_grad()
    def layout_miou(self, gen_vid: np.ndarray, gt_vid: np.ndarray, sample_ks=(3, 6, 9, 12)) -> List[float]:
        H, W = gen_vid.shape[1], gen_vid.shape[2]
        imgs = [gen_vid[k] for k in sample_ks] + [gt_vid[k] for k in sample_ks]
        ca = CS_TO_LAYOUT5[self.predict_classes(imgs, H, W)]
        n = len(sample_ks)
        out = []
        for i in range(n):
            valid = ca[i + n] != 255
            ious = [
                float(np.logical_and((ca[i] == c) & valid, (ca[i + n] == c) & valid).sum())
                / float(np.logical_or((ca[i] == c) & valid, (ca[i + n] == c) & valid).sum())
                for c in (0, 2, 4)
                if np.logical_or((ca[i] == c) & valid, (ca[i + n] == c) & valid).sum() > 150
            ]
            if ious:
                out.append(float(np.mean(ious)) * 100.0)
        return out
