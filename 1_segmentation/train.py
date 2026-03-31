# -*- coding: utf-8 -*-
"""
Segmentation training script
Usage: python train.py --config config_train.json
"""

import os
import sys
import json
import argparse
import random
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models import get_model
from data import SyntheticDataset, RealDataset, get_strong_augmentation, get_weak_augmentation, get_val_augmentation
from utils import CombinedLoss, calculate_iou


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train one epoch."""
    model.train()
    total_loss = 0
    total_iou = []

    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        iou, _ = calculate_iou(outputs, masks)
        total_iou.append(iou)
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'iou': f'{iou:.4f}'})

    return total_loss / len(dataloader), np.mean(total_iou)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    total_iou = []

    for images, masks in tqdm(dataloader, desc='Evaluating'):
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        loss = criterion(outputs, masks)

        total_loss += loss.item()
        iou, _ = calculate_iou(outputs, masks)
        total_iou.append(iou)

    return total_loss / len(dataloader), np.mean(total_iou)


def train_from_config(config_path):
    """Train from config file."""
    with open(config_path, 'r') as f:
        config = json.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Create output directory
    model_name = config['model']['name']
    exp_name = f"exp_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = os.path.join(config['output']['checkpoint_dir'], exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    writer = SummaryWriter(exp_dir)

    # Save config
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # Load datasets (simplified version)
    train_dataset = SyntheticDataset(
        config['data']['synthetic_dir'],
        transform=get_strong_augmentation()
    )

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'],
                              shuffle=True, num_workers=0)

    # Create model
    model = get_model(**config['model']).to(device)

    # Loss and optimizer
    class_weights = torch.tensor(config['loss']['class_weights'], dtype=torch.float32).to(device)
    criterion = CombinedLoss(class_weights=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

    # Training loop
    best_iou = 0
    for epoch in range(config['training']['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['training']['num_epochs']}")

        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")

        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('IoU/train', train_iou, epoch)

        # Save best model
        if train_iou > best_iou:
            best_iou = train_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(exp_dir, 'best_model.pth'))

    print(f"\nTraining complete. Best IoU: {best_iou:.4f}")
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config_train.json')
    args = parser.parse_args()
    train_from_config(args.config)
