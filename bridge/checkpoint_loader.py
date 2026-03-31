# -*- coding: utf-8 -*-
"""
Checkpoint 加载工具

支持从 checkpoints 文件夹自动匹配并加载预训练权重
"""

import os
import re
import glob
import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

def find_checkpoint(model_name: str, checkpoint_dir: str = None) -> Optional[str]:
    """
    根据模型名称自动查找匹配的 checkpoint

    匹配规则 (按优先级):
    1. 完全匹配: exp_{model_name}_YYYYMMDD_HHMMSS
    2. 包含匹配: 文件夹名包含 model_name
    3. 返回最新的匹配结果

    Args:
        model_name: 模型名称 (如 'unet', 'fcn_lite', 'deeplabv3plus')
        checkpoint_dir: checkpoints 文件夹路径。默认为 None，自动查找开源版本目录结构。

    Returns:
        checkpoint_path: 最佳匹配的 checkpoint 路径，无匹配返回 None
    """
    # 如果未指定 checkpoint_dir，尝试自动查找开源版本目录结构
    if checkpoint_dir is None:
        # 获取当前文件所在目录 (bridge/)
        current_dir = Path(__file__).parent.absolute()

        # 尝试从 1_segmentation/checkpoints 加载（开源版本结构）
        seg_checkpoint_dir = current_dir.parent / '1_segmentation' / 'checkpoints'
        if seg_checkpoint_dir.exists():
            checkpoint_dir = seg_checkpoint_dir
        else:
            # 向后兼容：使用相对路径 ../checkpoints
            checkpoint_dir = current_dir.parent / 'checkpoints'
    else:
        checkpoint_dir = Path(checkpoint_dir)
    """
    根据模型名称自动查找匹配的 checkpoint

    匹配规则 (按优先级):
    1. 完全匹配: exp_{model_name}_YYYYMMDD_HHMMSS
    2. 包含匹配: 文件夹名包含 model_name
    3. 返回最新的匹配结果

    Args:
        model_name: 模型名称 (如 'unet', 'fcn_lite', 'deeplabv3plus')
        checkpoint_dir: checkpoints 文件夹路径

    Returns:
        checkpoint_path: 最佳匹配的 checkpoint 路径，无匹配返回 None
    """
    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.exists():
        print(f"[WARNING] Checkpoint directory not found: {checkpoint_dir}")
        return None

    # 获取所有 exp_* 文件夹
    exp_dirs = [d for d in checkpoint_dir.iterdir() if d.is_dir() and d.name.startswith('exp_')]

    if not exp_dirs:
        print(f"[WARNING] No experiment directories found in {checkpoint_dir}")
        return None

    # 转换为小写进行匹配
    model_name_lower = model_name.lower()

    # 按优先级排序的匹配结果
    exact_matches = []  # 完全匹配: exp_{model_name}_*
    partial_matches = []  # 部分匹配: 包含 model_name

    for exp_dir in exp_dirs:
        dir_name_lower = exp_dir.name.lower()

        # 检查是否是完全匹配: exp_{model_name}_YYYYMMDD_HHMMSS
        pattern = rf'^exp_{re.escape(model_name_lower)}_\d{{8}}_\d{{6}}$'
        if re.match(pattern, dir_name_lower):
            exact_matches.append(exp_dir)
        # 检查是否包含模型名
        elif model_name_lower in dir_name_lower:
            partial_matches.append(exp_dir)

    # 选择最佳匹配
    selected_dir = None

    if exact_matches:
        # 如果有完全匹配，选择最新的（按文件夹名排序，时间戳越大越新）
        selected_dir = sorted(exact_matches, key=lambda x: x.name, reverse=True)[0]
        print(f"[INFO] Found exact match: {selected_dir.name}")
    elif partial_matches:
        # 否则选择最新的部分匹配
        selected_dir = sorted(partial_matches, key=lambda x: x.name, reverse=True)[0]
        print(f"[INFO] Found partial match: {selected_dir.name}")

    if selected_dir is None:
        print(f"[WARNING] No checkpoint found for model '{model_name}'")
        print(f"[INFO] Available checkpoints: {[d.name for d in exp_dirs[:5]]}...")
        return None

    # 查找 best_model.pth
    best_model_path = selected_dir / 'best_model.pth'

    if not best_model_path.exists():
        # 尝试查找其他 .pth 文件
        pth_files = list(selected_dir.glob('*.pth'))
        if pth_files:
            best_model_path = pth_files[0]
            print(f"[INFO] Using alternative checkpoint: {best_model_path.name}")
        else:
            print(f"[WARNING] No .pth file found in {selected_dir}")
            return None

    return str(best_model_path)


def load_pretrained_weights(
    model: nn.Module,
    checkpoint_path: str,
    strict: bool = False,
    load_encoder_only: bool = True,
    encoder_key_mapping: dict = None
) -> Dict:
    """
    加载预训练权重到模型

    Args:
        model: 目标模型
        checkpoint_path: checkpoint 文件路径
        strict: 是否严格匹配 (False时允许部分加载)
        load_encoder_only: 是否只加载编码器权重
        encoder_key_mapping: 键名映射字典 {old_prefix: new_prefix}

    Returns:
        info: 加载信息字典
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"[INFO] Loading checkpoint: {checkpoint_path}")

    # 加载 checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # 获取状态字典
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # 获取模型状态字典
    model_dict = model.state_dict()

    # 默认编码器键名映射: 原始分割模型 -> AC模型
    if encoder_key_mapping is None:
        encoder_key_mapping = {
            # 通用映射
            'inc.': 'encoder.inc.',
            'down1.': 'encoder.down1.',
            'down2.': 'encoder.down2.',
            'down3.': 'encoder.down3.',
            'down4.': 'encoder.down4.',
            # FCN/Deeplab
            'backbone.': 'encoder.backbone.',
            'conv1.': 'encoder.conv1.',
            'conv2.': 'encoder.conv2.',
            'conv3.': 'encoder.conv3.',
            'conv4.': 'encoder.conv4.',
            'conv5.': 'encoder.conv5.',
            'fc6.': 'encoder.fc6.',
            'fc7.': 'encoder.fc7.',
            'layer1.': 'encoder.layer1.',
            'layer2.': 'encoder.layer2.',
            'layer3.': 'encoder.layer3.',
            'layer4.': 'encoder.layer4.',
            'bn1.': 'encoder.bn1.',
            'maxpool.': 'encoder.maxpool.',
            'relu.': 'encoder.relu.',
            'aspp.': 'encoder.aspp.',
            'low_level_conv.': 'encoder.low_level_conv.',
            # MobileNetV2
            'encoder.features.': 'encoder.encoder.features.',
            'encoder.stage1.': 'encoder.stage1.',
            'encoder.stage2.': 'encoder.stage2.',
            'encoder.stage3.': 'encoder.stage3.',
            'encoder.stage4.': 'encoder.stage4.',
            'encoder.stage5.': 'encoder.stage5.',
            # Swin-UNet
            'patch_embed.': 'encoder.patch_embed.',
            'layers.': 'encoder.layers.',
        }

    # 过滤键名并处理映射
    filtered_state_dict = {}
    for k, v in state_dict.items():
        # 移除 'module.' 前缀（如果是多卡训练保存的）
        key = k.replace('module.', '')

        # 如果只加载编码器，跳过非编码器层
        if load_encoder_only:
            # 检查是否是编码器层的键
            is_encoder_key = (
                key.startswith('inc.') or key.startswith('down') or
                key.startswith('backbone.') or key.startswith('conv') or
                key.startswith('fc') or key.startswith('layer') or
                key.startswith('bn') or key.startswith('maxpool') or
                key.startswith('relu') or key.startswith('aspp') or
                key.startswith('low_level_conv') or key.startswith('encoder.')
            )
            if not is_encoder_key:
                continue

        # 应用键名映射
        mapped_key = key
        for old_prefix, new_prefix in encoder_key_mapping.items():
            if mapped_key.startswith(old_prefix):
                mapped_key = new_prefix + mapped_key[len(old_prefix):]
                break

        # 过滤掉 BN 层参数（AC模型中 BN 被替换为 Identity）
        if 'running_mean' in mapped_key or 'running_var' in mapped_key or 'num_batches_tracked' in mapped_key:
            continue

        filtered_state_dict[mapped_key] = v

    # 检查匹配的键
    matched_keys = set(filtered_state_dict.keys()) & set(model_dict.keys())
    unmatched_keys = set(filtered_state_dict.keys()) - set(model_dict.keys())
    missing_keys = set(model_dict.keys()) - set(filtered_state_dict.keys())

    print(f"[INFO] Matched keys: {len(matched_keys)}")
    if unmatched_keys:
        print(f"[INFO] Unmatched keys (skipped): {len(unmatched_keys)}")
        # 显示一些未匹配的键
        for k in list(unmatched_keys)[:5]:
            print(f"    - {k}")
    if missing_keys:
        print(f"[INFO] Missing keys (random init): {len(missing_keys)}")

    # 加载权重
    model_dict.update({k: filtered_state_dict[k] for k in matched_keys})
    model.load_state_dict(model_dict, strict=strict)

    # 提取训练信息
    info = {
        'checkpoint_path': checkpoint_path,
        'epoch': checkpoint.get('epoch', 'unknown'),
        'val_iou': checkpoint.get('val_iou', None),
        'matched_keys': len(matched_keys),
        'total_keys': len(model_dict),
    }

    if info['val_iou'] is not None:
        print(f"[INFO] Loaded weights from epoch {info['epoch']} (val_iou: {info['val_iou']:.4f})")
    else:
        print(f"[INFO] Loaded weights from epoch {info['epoch']}")

    return info


def load_model_with_checkpoint(
    model: nn.Module,
    model_name: str,
    checkpoint_dir: str = None,
    strict: bool = False,
    load_encoder_only: bool = True
) -> Tuple[nn.Module, Dict]:
    """
    自动查找并加载 checkpoint 到模型

    Args:
        model: 目标模型
        model_name: 模型名称
        checkpoint_dir: checkpoints 文件夹路径
        strict: 是否严格匹配
        load_encoder_only: 是否只加载编码器

    Returns:
        model: 加载权重后的模型
        info: 加载信息
    """
    checkpoint_path = find_checkpoint(model_name, checkpoint_dir)

    if checkpoint_path is None:
        print(f"[WARNING] Using randomly initialized weights for {model_name}")
        return model, {'checkpoint_path': None, 'epoch': 0}

    info = load_pretrained_weights(model, checkpoint_path, strict, load_encoder_only)

    return model, info


# 便捷函数
def load_unet(checkpoint_dir: str = None, **model_kwargs) -> nn.Module:
    """加载带权重的 U-Net"""
    from full_network import EncoderActorCritic

    model = EncoderActorCritic('unet', **model_kwargs)
    model, info = load_model_with_checkpoint(model, 'unet', checkpoint_dir)
    return model


def load_fcn_lite(checkpoint_dir: str = None, **model_kwargs) -> nn.Module:
    """加载带权重的 FCN-Lite"""
    from full_network import EncoderActorCritic

    model = EncoderActorCritic('fcn_lite', **model_kwargs)
    model, info = load_model_with_checkpoint(model, 'fcn_lite', checkpoint_dir)
    return model


def load_mobilenetv2(checkpoint_dir: str = None, **model_kwargs) -> nn.Module:
    """加载带权重的 MobileNetV2"""
    from full_network import EncoderActorCritic

    model = EncoderActorCritic('mobilenetv2', **model_kwargs)
    model, info = load_model_with_checkpoint(model, 'mobilenetv2', checkpoint_dir)
    return model


def load_deeplabv3plus(checkpoint_dir: str = None, **model_kwargs) -> nn.Module:
    """加载带权重的 DeepLabV3+"""
    from full_network import EncoderActorCritic

    model = EncoderActorCritic('deeplabv3plus', **model_kwargs)
    model, info = load_model_with_checkpoint(model, 'deeplabv3plus', checkpoint_dir)
    return model


def load_swin_unet(checkpoint_dir: str = None, **model_kwargs) -> nn.Module:
    """加载带权重的 Swin-UNet"""
    from full_network import EncoderActorCritic

    model = EncoderActorCritic('swin_unet', **model_kwargs)
    model, info = load_model_with_checkpoint(model, 'swin_unet', checkpoint_dir)
    return model


if __name__ == '__main__':
    """测试 checkpoint 加载功能"""
    print("=" * 70)
    print("Checkpoint Loader Test")
    print("=" * 70)

    # 测试查找功能
    print("\n[Test 1] Find Checkpoint")
    print("-" * 70)

    models = ['unet', 'fcn_lite', 'mobilenetv2', 'deeplabv3plus', 'swin_unet']

    for model_name in models:
        print(f"\nSearching for: {model_name}")
        checkpoint_path = find_checkpoint(model_name)
        if checkpoint_path:
            print(f"  Found: {checkpoint_path}")
        else:
            print(f"  Not found")

    # 测试加载功能（如果找到checkpoint）
    print("\n[Test 2] Load Weights")
    print("-" * 70)

    # 测试Swin-UNet加载
    checkpoint_path = find_checkpoint('swin_unet')
    if checkpoint_path:
        from full_network import EncoderActorCritic

        model = EncoderActorCritic('swin_unet', action_dim=5)
        info = load_pretrained_weights(model, checkpoint_path, load_encoder_only=True)

        print(f"\nLoaded {info['matched_keys']}/{info['total_keys']} layers")
        print(f"From epoch: {info['epoch']}, val_iou: {info.get('val_iou', 'N/A')}")
    else:
        print("Swin-UNet checkpoint not found, skipping load test")

    print("\n" + "=" * 70)
    print("Test Complete")
    print("=" * 70)
