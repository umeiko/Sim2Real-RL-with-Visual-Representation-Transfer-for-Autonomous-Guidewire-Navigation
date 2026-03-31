# RL Navigation Module

Train RL agents for autonomous guidewire navigation using PPO algorithm.

## Environment

The `GuideSim` environment simulates guidewire navigation in vascular structures:

- **State**: 256×256 grayscale fluoroscopy image
- **Actions**: 5 discrete actions
  - 0: Stop
  - 1: Advance (rotation + translation)
  - 2: Rotate CW
  - 3: Rotate CCW
  - 4: Pull back
- **Reward**: Based on progress toward target + collision penalty

## Visual Representation Transfer

The policy network uses pre-trained segmentation encoders:

```python
from networks import UNet_AC_Freeze

# Create network with frozen pre-trained encoder
model = UNet_AC_Freeze(
    input_channels=1,
    act_num=5,
    checkpoint_path='path/to/segmentation/checkpoint.pth'
)
```

## Training Modes

### 1. Freeze Mode (Recommended)
```python
# Freeze encoder, only train policy head
model.freeze_encoder()
```

### 2. Fine-tune Mode
```python
# Full network with small learning rate
optimizer = Adam(model.parameters(), lr=1e-5)
```

### 3. Drafter Mode (Baseline)
```python
# Train from scratch
model = UNet_AC_Drafter(input_channels=1, act_num=5)
```

## Domain Randomization

Applied during training for sim-to-real transfer:
- Random flipping (horizontal/vertical)
- Color jitter (brightness, contrast, saturation)
- Random crop and resize
- Random rotation (±2°)
- Normalization to [-1, 1]

## Usage

```bash
# Configure paths and hyperparameters
vim config.json

# Train
python train.py --config config.json

# Monitor
 tensorboard --logdir=./logs
```

## Multi-Process Training

For faster training with multiple environments:

```bash
python train_mp.py --config config.json --num-envs 8
```
