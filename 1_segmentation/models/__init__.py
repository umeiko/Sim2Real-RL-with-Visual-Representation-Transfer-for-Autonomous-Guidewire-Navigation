# -*- coding: utf-8 -*-
"""
模型定义模块
支持通过名称创建不同的分割模型

使用示例:
    from models import get_model, list_models

    # 列出所有可用模型
    print(list_models())

    # 创建 UNet 模型
    model = get_model('unet', n_channels=3, n_classes=2, bilinear=True)

    # 创建 FCN 模型 (支持 fcn8s/fcn16s/fcn32s)
    model = get_model('fcn', n_channels=1, n_classes=2, variant='fcn8s', pretrained=False)

    # 创建 DeepLabV3+ 模型
    model = get_model('deeplabv3plus', n_channels=1, n_classes=2, backbone='resnet50', pretrained=True)

    # 创建 MobileNetV2 模型 (轻量级)
    model = get_model('mobilenetv2', n_channels=1, n_classes=2, pretrained=True)
"""

import torch
import torch.nn as nn

# 导入所有模型
from .unet import UNet, MODEL_CONFIG as UNET_CONFIG
from .fcn import FCN, MODEL_CONFIG as FCN_CONFIG
from .fcn_lite import FCN_Lite, FCN_Lite_Tiny, MODEL_CONFIG as FCN_LITE_CONFIG
from .deeplabv3plus import DeepLabV3Plus, MODEL_CONFIG as DEEPLABV3PLUS_CONFIG
from .mobilenetv2_unet import MobileNetV2_UNet, MODEL_CONFIG as MOBILENETV2_CONFIG
from .swin_unet import SwinUNet, SwinUNetWrapper, MODEL_CONFIG as SWIN_UNET_CONFIG

# 模型注册表
_MODEL_REGISTRY = {
    'unet': {
        'class': UNet,
        'config': UNET_CONFIG
    },
    'fcn': {
        'class': FCN,
        'config': FCN_CONFIG
    },
    'fcn_lite': {
        'class': FCN_Lite,
        'config': FCN_LITE_CONFIG
    },
    'fcn_lite_tiny': {
        'class': FCN_Lite_Tiny,
        'config': FCN_LITE_CONFIG
    },
    'deeplabv3plus': {
        'class': DeepLabV3Plus,
        'config': DEEPLABV3PLUS_CONFIG
    },
    'mobilenetv2': {
        'class': MobileNetV2_UNet,
        'config': MOBILENETV2_CONFIG
    },
    'swin_unet': {
        'class': SwinUNetWrapper,
        'config': SWIN_UNET_CONFIG
    },
}


def get_model(model_name: str, **kwargs) -> nn.Module:
    """
    通过名称创建模型

    Args:
        model_name: 模型名称，如 'unet', 'fcn', 'mobilenetv2'
        **kwargs: 传递给模型构造函数的参数

    Returns:
        初始化后的模型实例

    Raises:
        ValueError: 如果模型名称不存在
    """
    model_name = model_name.lower()

    if model_name not in _MODEL_REGISTRY:
        available = list(_MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model: '{model_name}'. "
            f"Available models: {available}"
        )

    model_class = _MODEL_REGISTRY[model_name]['class']
    return model_class(**kwargs)


def list_models():
    """
    列出所有可用的模型

    Returns:
        dict: 模型名称到配置的映射
    """
    return {
        name: info['config']
        for name, info in _MODEL_REGISTRY.items()
    }


def get_model_info(model_name: str):
    """
    获取模型的详细信息

    Args:
        model_name: 模型名称

    Returns:
        dict: 模型配置信息
    """
    model_name = model_name.lower()

    if model_name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: '{model_name}'")

    return _MODEL_REGISTRY[model_name]['config']


def register_model(name: str, model_class, config: dict):
    """
    注册新模型到模型库

    Args:
        name: 模型名称
        model_class: 模型类
        config: 模型配置信息
    """
    _MODEL_REGISTRY[name.lower()] = {
        'class': model_class,
        'config': config
    }


def create_model_from_config(config: dict) -> nn.Module:
    """
    从配置字典创建模型

    Args:
        config: 包含 'name' 和其他模型参数的字典

    Returns:
        初始化后的模型实例

    Example:
        config = {
            'name': 'unet',
            'n_channels': 3,
            'n_classes': 2,
            'bilinear': True
        }
        model = create_model_from_config(config)
    """
    model_config = config.copy()
    model_name = model_config.pop('name')
    return get_model(model_name, **model_config)


__all__ = [
    'get_model',
    'list_models',
    'get_model_info',
    'register_model',
    'create_model_from_config',
    # 导出具体模型类
    'UNet',
    'FCN',
    'FCN_Lite',
    'FCN_Lite_Tiny',
    'DeepLabV3Plus',
    'MobileNetV2_UNet',
    'SwinUNet',
]
