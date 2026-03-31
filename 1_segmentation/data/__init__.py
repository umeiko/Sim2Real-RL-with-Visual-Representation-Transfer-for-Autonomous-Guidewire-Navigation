# -*- coding: utf-8 -*-
"""
Segmentation Data Loaders
"""

from .dataloaders import (
    SyntheticDataset, RealDataset,
    get_strong_augmentation, get_weak_augmentation, get_val_augmentation
)

__all__ = [
    'SyntheticDataset', 'RealDataset',
    'get_strong_augmentation', 'get_weak_augmentation', 'get_val_augmentation'
]
