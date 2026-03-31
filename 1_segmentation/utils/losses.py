# -*- coding: utf-8 -*-
"""
Segmentation training utilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiceLoss(nn.Module):
    """Dice Loss for handling class imbalance."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1])
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()

        # Only compute foreground class Dice
        inputs_fg = inputs[:, 1, :, :]
        targets_fg = targets_one_hot[:, 1, :, :]

        intersection = (inputs_fg * targets_fg).sum()
        dice = (2. * intersection + self.smooth) / (
            inputs_fg.sum() + targets_fg.sum() + self.smooth
        )
        return 1 - dice


class CombinedLoss(nn.Module):
    """CE + Dice combined loss."""

    def __init__(self, ce_weight=1.0, dice_weight=1.0, class_weights=None):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice = DiceLoss()

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


def calculate_iou(pred, target, num_classes=2):
    """Calculate IoU (Intersection over Union)."""
    pred = pred.argmax(dim=1)
    ious = []

    for cls in range(num_classes):
        pred_mask = (pred == cls)
        target_mask = (target == cls)

        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()

        if union == 0:
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())

    mean_iou = np.nanmean(ious)
    return mean_iou, ious
