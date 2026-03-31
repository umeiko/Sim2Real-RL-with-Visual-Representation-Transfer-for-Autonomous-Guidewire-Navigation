# Segmentation Training Configurations

本目录包含不同编码器的分割训练配置示例。

## 配置文件列表

| 配置文件 | 编码器 | 参数量 | 特点 | 适用场景 |
|----------|--------|--------|------|----------|
| `config_unet.json` | U-Net | ~31M | 经典结构，跳跃连接 | 通用场景，推荐首选 |
| `config_deeplabv3plus.json` | DeepLabV3+ (ResNet50) | ~42M | ASPP多尺度，全局上下文 | 复杂血管结构 |
| `config_fcn_lite.json` | FCN-Lite | ~15M | 轻量快速 | 实时推理需求 |
| `config_mobilenetv2.json` | MobileNetV2-UNet | ~5M | 超轻量 | 边缘设备部署 |
| `config_swin_unet.json` | Swin-UNet | ~28M | 纯Transformer | 全局建模能力强 |

## 快速开始

### 1. 选择配置

根据需求选择合适的配置文件：

```bash
# 通用推荐
python train.py --config configs/config_unet.json

# 高精度需求
python train.py --config configs/config_deeplabv3plus.json

# 边缘部署
python train.py --config configs/config_mobilenetv2.json
```

### 2. 修改数据路径

编辑配置文件中的 `data` 部分，确保路径正确：

```json
"data": {
  "synthetic_dir": "../dataset/segmentation/Synthetic_Seg_data",
  "real_datasets": {
    "T1T2": {
      "data_path": "../dataset/segmentation/T1T2.hdf5",
      "label_path": "../dataset/segmentation/T1T2_label.hdf5"
    }
  }
}
```

### 3. 调整训练参数

根据GPU资源调整：

```json
"training": {
  "batch_size": 16,        // 根据显存调整
  "learning_rate": 0.0001, // 大模型使用更小学习率
  "num_epochs": 100
}
```

## 配置参数说明

### 模型参数 (`model`)

| 参数 | U-Net | DeepLabV3+ | FCN-Lite | MobileNetV2 | Swin-UNet |
|------|-------|------------|----------|-------------|-----------|
| `n_channels` | 输入通道数 (1=灰度, 3=RGB) | - | - | - | `in_channels` |
| `n_classes` | 分割类别数 (2=二分类) | - | - | - | `num_classes` |
| `bilinear` | 双线性插值上采样 | - | - | - | - |
| `backbone` | - | resnet50/mobilenetv2 | - | - | - |
| `variant` | - | - | fcn8s/fcn16s/fcn32s | - | - |
| `width_mult` | - | - | - | 1.0/0.5/0.35 | - |
| `embed_dim` | - | - | - | - | 96/128 |
| `depths` | - | - | - | - | [2,2,2,2] |

### 数据参数 (`data`)

| 参数 | 说明 |
|------|------|
| `use_synthetic` | 是否使用合成数据 |
| `synthetic_dir` | 合成数据目录路径 |
| `real_datasets` | 真实数据集配置 |
| `T1T2.enabled` | 是否启用T1T2数据集 |
| `T1T2.data_path` | HDF5数据文件路径 |
| `T1T2.label_path` | HDF5标签文件路径 |
| `T1T2.indices` | 数据索引范围 [start, end] |

### 混合训练 (`mixed_training`)

| 参数 | 说明 |
|------|------|
| `enabled` | 是否启用混合训练 |
| `synthetic_ratio` | 合成数据比例 (0.75=75%合成+25%真实) |

### 训练参数 (`training`)

| 参数 | 说明 |
|------|------|
| `batch_size` | 批次大小 (根据显存调整) |
| `num_epochs` | 训练轮数 |
| `learning_rate` | 初始学习率 |
| `weight_decay` | 权重衰减 (L2正则化) |
| `scheduler.factor` | 学习率衰减因子 |
| `scheduler.patience` | 学习率衰减等待epoch数 |
| `early_stopping.patience` | 早停等待epoch数 |

### 损失函数 (`loss`)

| 参数 | 说明 |
|------|------|
| `type` | 损失函数类型 (CombinedLoss=CE+Dice) |
| `ce_weight` | 交叉熵损失权重 |
| `dice_weight` | Dice损失权重 |
| `class_weights` | 类别权重 [背景, 前景] |

## 不同模型对比

### 推理速度 (256x256输入)

| 模型 | 参数量 | GPU推理 (ms) | CPU推理 (ms) |
|------|--------|--------------|--------------|
| MobileNetV2 | ~5M | 8 | 45 |
| FCN-Lite | ~15M | 12 | 70 |
| U-Net | ~31M | 18 | 120 |
| Swin-UNet | ~28M | 22 | 180 |
| DeepLabV3+ | ~42M | 25 | 200 |

### 显存占用 (batch_size=16)

| 模型 | 训练显存 (GB) | 推荐batch_size |
|------|---------------|----------------|
| MobileNetV2 | ~4 | 32 |
| FCN-Lite | ~6 | 16 |
| U-Net | ~8 | 16 |
| Swin-UNet | ~10 | 8 |
| DeepLabV3+ | ~12 | 12 |

## 自定义配置

复制现有配置文件并修改：

```bash
cp configs/config_unet.json configs/my_config.json
# 编辑 my_config.json
python train.py --config configs/my_config.json
```
