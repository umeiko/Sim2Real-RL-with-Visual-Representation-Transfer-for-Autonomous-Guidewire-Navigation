# Sim2Real RL with Visual Representation Transfer for Autonomous Guidewire Navigation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official implementation of the paper **"Sim2Real RL with Visual Representation Transfer for Autonomous Guidewire Navigation"**.

## Overview

This project presents a **segmentation-then-RL** framework for autonomous guidewire navigation in endovascular interventions. The key innovation is **visual representation transfer**, where segmentation models pre-trained on mixed synthetic and real data serve as visual encoders for reinforcement learning agents, enabling effective sim-to-real transfer.

![Framework Overview](docs/framework.png)

## Key Features

- **Multi-Architecture Segmentation**: Supports U-Net, DeepLabV3+, FCN-Lite, Swin-UNet, and MobileNetV2
- **Mixed Training Strategy**: Combines synthetic (4045 samples) and real clinical data (436+ samples)
- **Visual Representation Transfer**: Pre-trained segmentation encoders → RL policy networks
- **Multiple Transfer Modes**:
  - `Freeze`: Frozen encoder + trained policy head
  - `Fine-tune`: Full network fine-tuning
  - `Drafter`: Training from scratch (baseline)
- **Domain Randomization**: Built-in for sim-to-real adaptation
- **Comprehensive Evaluation**: Automated metrics and visualization

## Repository Structure

```
.
├── 1_segmentation/          # Segmentation module
│   ├── models/              # Network architectures (UNet, DeepLabV3+, Swin-UNet, etc.)
│   ├── configs/             # Training configurations for different encoders
│   │   ├── config_unet.json
│   │   ├── config_deeplabv3plus.json
│   │   ├── config_swin_unet.json
│   │   ├── config_mobilenetv2.json
│   │   └── ...
│   ├── data/                # Data loaders
│   ├── utils/               # Loss functions and utilities
│   ├── train.py             # Training script
│   └── config_train.json    # Default configuration (U-Net)
│
├── 2_rl_navigation/         # RL navigation module
│   ├── envs/             # Simulation environments
│   ├── agents/           # RL agents (PPO)
│   ├── networks/         # Policy networks
│   ├── train.py          # Training script
│   └── config.json       # Configuration template
│
├── bridge/               # Model bridge (representation transfer)
│   ├── encoder_extractors.py
│   ├── actor_critic_head.py
│   ├── full_network.py
│   └── checkpoint_loader.py
│
├── docs/                 # Documentation
├── scripts/              # Utility scripts
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.10+ with CUDA (recommended)
- 8GB+ GPU memory (for training)

### Setup

```bash
# Clone the repository
git clone https://github.com/umeiko/Sim2Real-RL-with-Visual-Representation-Transfer-for-Autonomous-Guidewire-Navigation.git
cd Sim2Real-RL-with-Visual-Representation-Transfer-for-Autonomous-Guidewire-Navigation

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Segmentation Training

Train a segmentation model with mixed synthetic and real data:

```bash
cd 1_segmentation

# Option 1: Use default U-Net configuration
python train.py --config config_train.json

# Option 2: Use other encoder configurations (see configs/ directory)
python train.py --config configs/config_deeplabv3plus.json  # DeepLabV3+ with ResNet50
python train.py --config configs/config_swin_unet.json      # Swin Transformer
python train.py --config configs/config_mobilenetv2.json    # MobileNetV2 (lightweight)
python train.py --config configs/config_fcn_lite.json       # FCN-Lite (fast inference)

# Option 3: Train lightweight models for edge deployment
python train.py --config configs/config_fcn_lite_tiny.json      # Ultra-lightweight (~3M params)
python train.py --config configs/config_deeplabv3plus_lite.json  # MobileNetV2 backbone
```

The trained model will be saved to `checkpoints/exp_{model_name}_{timestamp}/best_model.pth`.

**Available Encoders:**

| Encoder | Config File | Params | Speed | Best For |
|---------|-------------|--------|-------|----------|
| U-Net | `config_unet.json` | ~31M | Medium | General purpose |
| DeepLabV3+ (ResNet50) | `config_deeplabv3plus.json` | ~42M | Slow | Complex structures |
| DeepLabV3+ (MobileNetV2) | `config_deeplabv3plus_lite.json` | ~12M | Fast | Mobile deployment |
| FCN-Lite | `config_fcn_lite.json` | ~15M | Fast | Real-time inference |
| FCN-Lite-Tiny | `config_fcn_lite_tiny.json` | ~3M | Very Fast | Edge devices |
| MobileNetV2-UNet | `config_mobilenetv2.json` | ~5M | Very Fast | Resource-constrained |
| Swin-UNet | `config_swin_unet.json` | ~28M | Medium | Global context modeling |

### 2. RL Navigation Training

Train the RL agent with visual representation transfer:

```bash
cd rl_navigation

# Edit config.json to set the checkpoint path from segmentation
# Then run training
python train.py --config config.json
```

### 3. Visual Representation Transfer

The bridge module automatically loads pre-trained segmentation weights:

```python
from bridge import EncoderActorCritic

# Create RL network with pre-trained encoder
model = EncoderActorCritic(
    encoder_type='unet',           # or 'deeplabv3plus', 'fcn_lite', etc.
    action_dim=5,
    hidden_dim=2048,
    encoder_params={'bilinear': True}
)

# Load pre-trained weights (automatic from checkpoints/)
# The model will automatically find and load matching checkpoint
```

## Configuration

### Segmentation Config (1_segmentation/config_train.json)

Example configuration for U-Net (default):

```json
{
  "model": {
    "name": "unet",
    "n_channels": 1,
    "n_classes": 2,
    "bilinear": true
  },
  "data": {
    "use_synthetic": true,
    "synthetic_dir": "../dataset/segmentation/Synthetic_Seg_data",
    "real_datasets": {
      "T1T2": {
        "enabled": true,
        "data_path": "../dataset/segmentation/T1T2.hdf5",
        "label_path": "../dataset/segmentation/T1T2_label.hdf5"
      }
    }
  },
  "mixed_training": {
    "enabled": true,
    "synthetic_ratio": 0.75
  }
}
```

For other encoders (DeepLabV3+, Swin-UNet, MobileNetV2, etc.), see `1_segmentation/configs/README.md`.

### RL Config (config.json)

```json
{
  "model": {
    "name": "unet_ac",
    "input_channels": 1,
    "act_num": 5
  },
  "training": {
    "num_episodes": 1000,
    "batch_size": 64,
    "learning_rate": 0.0003
  }
}
```

## Training Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| `Freeze` | Pre-trained encoder frozen, only train policy head | Fast adaptation, less forgetting |
| `Fine-tune` | Full network fine-tuning with small LR | Better task performance |
| `Drafter` | Train from scratch | Baseline comparison |

## Results

Our method achieves superior performance on real clinical data through effective visual representation transfer from mixed-domain pre-training.

## Citation

If you find this work useful, please cite

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Segmentation models adapted from various open-source implementations
- RL framework based on PPO algorithm
- Thanks to the medical imaging community for datasets and benchmarks

## Contact

For questions or issues, please open an issue on GitHub or contact the authors.
