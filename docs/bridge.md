# Visual Representation Transfer for RL

This module provides the bridge between pre-trained segmentation models and RL policy networks.

## Architecture

```
Input Image (1, 256, 256)
    ↓
[Segmentation Encoder] (Pre-trained)
    ↓
[Auxiliary Layer] (Optional)
    ↓
[Actor-Critic Head]
    ↓
Action Probabilities + State Value
```

## Supported Encoders

| Encoder | Output Channels | Aux Layer Required |
|---------|-----------------|-------------------|
| U-Net | 512/1024 | Yes |
| DeepLabV3+ | 304 | Yes |
| FCN-Lite | 512 | No |
| MobileNetV2 | 1280 | Yes |
| Swin-UNet | 768 | Yes |

## Usage

```python
from bridge import EncoderActorCritic

# Create model with pre-trained encoder
model = EncoderActorCritic(
    encoder_type='unet',
    action_dim=5,
    hidden_dim=2048,
    encoder_params={'bilinear': True},
    use_aux_layer=True
)

# Forward pass
action_probs, state_value = model(state)

# Freeze encoder for representation transfer
model.freeze_encoder()
```

## Checkpoint Loading

The `checkpoint_loader` automatically:
1. Finds matching checkpoints by encoder type
2. Loads compatible layers (encoder only or full network)
3. Reports matching statistics

```python
from bridge import load_model_with_checkpoint

model, info = load_model_with_checkpoint(
    model,
    encoder_type='unet',
    checkpoint_dir='./checkpoints'
)
```
