"""
Moment-based radial variance loss (Eqs 3-7 of the manuscript) and a Detectron2
mask head that trains with  L_mask = L_BCE + lambda_Rad * L_Rad  (Eq 8).

L_Rad is computed on the soft mask probabilities of each RoI (28 x 28 in the
standard Mask R-CNN mask head):

    centroid   c = sum(M * p) / sum(M)
    radius     r(x, y) = |p - c|
    mean       rbar = sum(M * r) / sum(M)
    variance   Var_r = sum(M * (r - rbar)^2) / sum(M)
    loss       L_Rad = Var_r / (rbar^2 + eps)

A uniformly filled disk gives L_Rad = 1/8 (S1 Appendix).
"""
import torch
from detectron2.layers import cat
from detectron2.modeling.roi_heads import ROI_MASK_HEAD_REGISTRY
from detectron2.modeling.roi_heads.mask_head import (
    MaskRCNNConvUpsampleHead,
    mask_rcnn_inference,
    mask_rcnn_loss,
)

EPS = 1e-6
MIN_MASS = 5.0  # masks with less total probability than this contribute zero loss


def radial_variance_loss(probs, eps=EPS, min_mass=MIN_MASS):
    """probs: (N, H, W) mask probabilities. Returns the mean L_Rad over the N masks;
    nearly empty masks (total probability < min_mass) count as zero."""
    if probs.numel() == 0:
        return probs.sum() * 0
    n, h, w = probs.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=probs.device, dtype=probs.dtype),
        torch.arange(w, device=probs.device, dtype=probs.dtype),
        indexing="ij",
    )
    mass = probs.sum(dim=(1, 2)) + eps
    cx = (probs * xx).sum(dim=(1, 2)) / mass
    cy = (probs * yy).sum(dim=(1, 2)) / mass
    r = torch.sqrt((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2 + eps)
    rbar = (probs * r).sum(dim=(1, 2)) / mass
    var = (probs * (r - rbar[:, None, None]) ** 2).sum(dim=(1, 2)) / mass
    per_mask = var / (rbar ** 2 + eps)
    per_mask = torch.where(mass < min_mass, torch.zeros_like(per_mask), per_mask)
    return per_mask.mean()


def _gt_class_logits(mask_logits, instances):
    """Select, for each foreground RoI, the mask logits of its ground-truth class."""
    if mask_logits.size(1) == 1:
        return mask_logits[:, 0]
    gt_classes = cat([inst.gt_classes for inst in instances if len(inst) > 0], dim=0)
    idx = torch.arange(mask_logits.size(0), device=mask_logits.device)
    return mask_logits[idx, gt_classes]


@ROI_MASK_HEAD_REGISTRY.register()
class MaskHeadRadialVariance(MaskRCNNConvUpsampleHead):
    """Standard Mask R-CNN mask head; the training loss adds lambda_Rad * L_Rad."""

    lambda_rad = 0.1  # set from the command line in train_maskrcnn.py

    def forward(self, x, instances):
        x = self.layers(x)
        if self.training:
            loss_bce = mask_rcnn_loss(x, instances, self.vis_period)
            if x.size(0) == 0:
                loss_rad = x.sum() * 0
            else:
                probs = torch.sigmoid(_gt_class_logits(x, instances))
                loss_rad = radial_variance_loss(probs)
            return {"loss_mask": (loss_bce + self.lambda_rad * loss_rad) * self.loss_weight}
        mask_rcnn_inference(x, instances)
        return instances
