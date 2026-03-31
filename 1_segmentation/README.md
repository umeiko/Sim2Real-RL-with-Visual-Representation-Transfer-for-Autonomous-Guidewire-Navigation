# Segmentation Module

Train segmentation models with mixed synthetic and real clinical data.

## Supported Models

- **U-Net**: Classic architecture with skip connections (~13M params)
- **DeepLabV3+**: ASPP multi-scale context (~40M params with ResNet50)
- **FCN-Lite**: Lightweight FCN variant (~2M params)
- **MobileNetV2**: Edge-friendly efficient network (~5.5M params)
- **Swin-UNet**: Transformer-based architecture (~28M params)

## Data Format

### Synthetic Data
```
Synthetic_Seg_data/
├── images/
│   ├── 0000.png
│   ├── 0001.png
│   └── ...
└── masks/
    ├── 0000.png
    ├── 0001.png
    └── ...
```

### Real Clinical Data (HDF5)
```
T1T2.hdf5
└── T1T2: (N, H, W, 3) uint8 images

T1T2_label.hdf5
└── label: (N, H, W, 1) uint8 masks
```

## Mixed Training

The training uses a fixed-ratio batch strategy:
- 75% synthetic data (with strong augmentation)
- 25% real data (with weak augmentation)

This ensures the model learns both perfect geometry and real-world noise adaptation.

## Usage

```bash
# Edit configuration
vim config_train.json

# Run training
python train.py --config config_train.json

# Monitor with TensorBoard
tensorboard --logdir=./checkpoints
```

## Augmentation

### Synthetic Data (Strong)
- Gaussian noise (σ ∈ [5, 20])
- Gaussian blur (σ ∈ [0.5, 2.0])
- Brightness/contrast (±30%)
- Cutout (1-3 blocks)
- Elastic deformation
- Rotation (±30°)

### Real Data (Weak)
- Horizontal/vertical flip
- Slight rotation (±15°)
- Slight brightness (±10%)
