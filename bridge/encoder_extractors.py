# -*- coding: utf-8 -*-
"""
编码器提取模块 - 无BN版本

支持从预训练分割模型中提取编码器，用于构建Actor-Critic决策网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class DeepLabV3PlusEncoder(nn.Module):
    """
    DeepLabV3+ 编码器提取器（无BN版本）

    提取ASPP特征和低层特征，融合后输出
    """
    def __init__(self, backbone='resnet50', pretrained=True):
        super().__init__()

        # 导入DeepLabV3+并提取编码器部分
        from models.deeplabv3plus import DeepLabV3Plus

        # 创建临时模型来获取编码器结构
        temp_model = DeepLabV3Plus(
            n_channels=1,
            n_classes=2,
            backbone=backbone,
            pretrained=pretrained
        )

        # 复制编码器组件
        self.conv1 = temp_model.conv1
        self.bn1 = temp_model.bn1
        self.relu = temp_model.relu
        self.maxpool = temp_model.maxpool
        self.layer1 = temp_model.layer1
        self.layer2 = temp_model.layer2
        self.layer3 = temp_model.layer3
        self.layer4 = temp_model.layer4

        # 提取ASPP
        self.aspp = temp_model.aspp

        # 低层特征投影（移除BN）
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.ReLU(inplace=True)
        )

        # 移除所有BatchNorm层
        self._remove_batchnorm(self)

    def _remove_batchnorm(self, module):
        """递归移除所有BatchNorm层"""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                # 用Identity替换BN
                setattr(module, name, nn.Identity())
            else:
                self._remove_batchnorm(child)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            fused_features: (B, 304, H/4, W/4) 融合特征
        """
        input_size = x.size()[2:]

        # 输入适配
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        # Backbone前向传播获取多尺度特征
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)   # 低层特征: (B, 256, H/4, W/4)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)  # 高层特征: (B, 2048, H/32, W/32)

        # ASPP处理高层特征
        aspp_feat = self.aspp(x4)  # (B, 256, H/32, W/32)

        # 上采样ASPP特征到与x1相同尺寸
        aspp_feat = F.interpolate(
            aspp_feat,
            size=x1.size()[2:],
            mode='bilinear',
            align_corners=True
        )  # (B, 256, H/4, W/4)

        # 投影低层特征
        low_feat = self.low_level_conv(x1)  # (B, 48, H/4, W/4)

        # 融合特征
        fused = torch.cat([aspp_feat, low_feat], dim=1)  # (B, 304, H/4, W/4)

        return fused


class MobileNetV2Encoder(nn.Module):
    """
    MobileNetV2 编码器提取器（无BN版本）

    需要辅助线性层处理跳跃连接特征
    """
    def __init__(self, width_mult=1.0, pretrained=True):
        super().__init__()

        from models.mobilenetv2_unet import MobileNetV2_UNet

        # 创建临时模型
        temp_model = MobileNetV2_UNet(
            n_channels=1,
            n_classes=2,
            pretrained=pretrained,
            width_mult=width_mult
        )

        # 复制编码器组件
        encoder = temp_model.encoder
        self.stage1 = encoder.stage1
        self.stage2 = encoder.stage2
        self.stage3 = encoder.stage3
        self.stage4 = encoder.stage4
        self.stage5 = encoder.stage5

        # 记录输出通道数 (stage5输出1280通道)
        self.out_channels = 1280

        # 移除BN层
        self._remove_batchnorm(self)

    def _remove_batchnorm(self, module):
        """递归移除所有BatchNorm层"""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
            else:
                self._remove_batchnorm(child)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            x5: (B, 1280, H/32, W/32) 编码器最终输出
            skip_features: list 跳跃连接特征 [x1, x2, x3, x4]
        """
        # 输入适配
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        # MobileNetV2编码器前向传播
        x1 = self.stage1(x)   # 1/2
        x2 = self.stage2(x1)  # 1/4
        x3 = self.stage3(x2)  # 1/8
        x4 = self.stage4(x3)  # 1/16
        x5 = self.stage5(x4)  # 1/32, 1280通道

        skip_features = [x1, x2, x3, x4]

        return x5, skip_features


class FCNLiteEncoder(nn.Module):
    """
    FCN-Lite 编码器提取器（无BN版本）

    直接输出fc7特征，不需要辅助线性层
    """
    def __init__(self, variant='fcn8s', base_channels=32):
        super().__init__()

        from models.fcn_lite import FCN_Lite

        # 创建临时模型
        temp_model = FCN_Lite(
            n_channels=1,
            n_classes=2,
            variant=variant,
            base_channels=base_channels
        )

        # 提取backbone
        self.backbone = temp_model.backbone
        self.out_channels = base_channels * 16

        # 移除BN层
        self._remove_batchnorm(self)

    def _remove_batchnorm(self, module):
        """递归移除所有BatchNorm层"""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
            else:
                self._remove_batchnorm(child)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            fc7_features: (B, C, H/32, W/32) fc7层输出
        """
        # 输入适配
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)

        # Backbone前向传播
        x7, _, _ = self.backbone(x)

        return x7


class UNetEncoder(nn.Module):
    """
    U-Net 编码器提取器（无BN版本）

    提取U-Net的编码器路径（下采样部分）
    """
    def __init__(self, bilinear=True):
        super().__init__()

        from models.unet import UNet

        # 创建临时模型
        temp_model = UNet(
            n_channels=1,
            n_classes=2,
            bilinear=bilinear
        )

        # 提取编码器组件（下采样路径）
        self.inc = temp_model.inc
        self.down1 = temp_model.down1
        self.down2 = temp_model.down2
        self.down3 = temp_model.down3
        self.down4 = temp_model.down4

        # 记录输出通道数
        # U-Net编码器最终输出1024通道 (bilinear=True时为512)
        factor = 2 if bilinear else 1
        self.out_channels = 1024 // factor
        self.bilinear = bilinear

        # 移除BN层
        self._remove_batchnorm(self)

    def _remove_batchnorm(self, module):
        """递归移除所有BatchNorm层"""
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.Identity())
            else:
                self._remove_batchnorm(child)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            x5: (B, C, H/16, W/16) 编码器最深层特征
            skip_features: list [x1, x2, x3, x4] 跳跃连接特征
        """
        # U-Net编码器前向传播
        x1 = self.inc(x)       # (B, 64, 256, 256)
        x2 = self.down1(x1)    # (B, 128, 128, 128)
        x3 = self.down2(x2)    # (B, 256, 64, 64)
        x4 = self.down3(x3)    # (B, 512, 32, 32)
        x5 = self.down4(x4)    # (B, 512 or 1024, 16, 16)

        skip_features = [x1, x2, x3, x4]

        return x5, skip_features


class AuxHiddenLayer(nn.Module):
    """
    辅助隐藏层（无BN版本）

    用于处理跳跃连接特征，降维至固定维度
    """
    def __init__(self, in_channels: int, hidden_dim: int = 2048):
        super().__init__()

        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_channels, hidden_dim)
        self.relu = nn.ReLU(inplace=True)

        # 初始化 fc 层，使输出更稳定
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) 特征图

        Returns:
            hidden: (B, hidden_dim) 隐藏层特征
        """
        x = self.pool(x)
        x = self.flatten(x)
        # 对输入特征进行归一化，防止过大值
        x = x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)
        x = self.fc(x)
        x = self.relu(x)
        return x


class SwinUNetEncoder(nn.Module):
    """
    Swin-UNet 编码器提取器（无BN版本）

    提取Swin-UNet的编码器部分，用于构建Actor-Critic决策网络
    """
    def __init__(self, img_size=256, patch_size=4, in_channels=1, num_classes=2,
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 window_size=8, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1):
        super().__init__()

        from models.swin_unet import SwinUNet

        # 创建临时模型来获取编码器结构
        temp_model = SwinUNet(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate
        )

        # 提取编码器组件
        self.patch_embed = temp_model.patch_embed
        self.layers = temp_model.layers

        # 记录输出通道数
        self.out_channels = int(embed_dim * 2 ** (len(depths) - 1))
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size

        # 移除所有BatchNorm层（如果有的话）
        self._remove_batchnorm(self)

    def _remove_batchnorm(self, module):
        """递归移除所有BatchNorm层"""
        for name, child in list(module.named_children()):
            if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm1d)):
                setattr(module, name, nn.Identity())
            else:
                self._remove_batchnorm(child)

    def forward(self, x):
        """
        前向传播

        Args:
            x: (B, C, H, W) 输入图像

        Returns:
            x: (B, C, H/16, W/16) 编码器最深层特征（patch_embed后4次下采样）
            skip_features: list 跳跃连接特征
        """
        B, C, H, W = x.shape

        # Patch Embedding
        x = self.patch_embed(x)  # (B, H/patch_size * W/patch_size, embed_dim)
        H_p, W_p = self.grid_size, self.grid_size

        # 编码器
        skip_connections = []
        for i, layer in enumerate(self.layers):
            x, H_p, W_p, x_down, H_d, W_d = layer(x, H_p, W_p)
            skip_connections.append(x)
            x = x_down
            H_p, W_p = H_d, W_d

        # 将Transformer输出重塑为特征图格式
        B, L, C = x.shape
        x = x.transpose(1, 2).view(B, C, H_p, W_p)

        return x, skip_connections


def create_encoder(encoder_type: str, **kwargs) -> nn.Module:
    """
    工厂函数：创建指定类型的编码器

    Args:
        encoder_type: 'deeplabv3plus', 'mobilenetv2', 'fcn_lite', 'swin_unet'
        **kwargs: 编码器特定参数

    Returns:
        encoder: 无BN版本的编码器
    """
    encoders = {
        'deeplabv3plus': DeepLabV3PlusEncoder,
        'mobilenetv2': MobileNetV2Encoder,
        'fcn_lite': FCNLiteEncoder,
        'swin_unet': SwinUNetEncoder,
        'swin': SwinUNetEncoder,  # 别名
    }

    if encoder_type not in encoders:
        raise ValueError(f"Unknown encoder type: {encoder_type}. "
                        f"Available: {list(encoders.keys())}")

    return encoders[encoder_type](**kwargs)


if __name__ == '__main__':
    """测试编码器提取"""
    print("=" * 60)
    print("Testing Encoder Extractors (No BN)")
    print("=" * 60)

    # 测试输入
    x = torch.randn(2, 1, 256, 256)

    # 测试DeepLabV3+编码器
    print("\n1. DeepLabV3+ Encoder:")
    enc1 = DeepLabV3PlusEncoder(backbone='resnet50', pretrained=False)
    out1 = enc1(x)
    print(f"   Output shape: {out1.shape}")
    print(f"   Has BN: {any(isinstance(m, nn.BatchNorm2d) for m in enc1.modules())}")

    # 测试MobileNetV2编码器
    print("\n2. MobileNetV2 Encoder:")
    enc2 = MobileNetV2Encoder(width_mult=1.0, pretrained=False)
    out2, skips = enc2(x)
    print(f"   Output shape: {out2.shape}")
    print(f"   Skip features: {len(skips)}")
    print(f"   Has BN: {any(isinstance(m, nn.BatchNorm2d) for m in enc2.modules())}")

    # 测试FCN-Lite编码器
    print("\n3. FCN-Lite Encoder:")
    enc3 = FCNLiteEncoder(variant='fcn8s', base_channels=32)
    out3 = enc3(x)
    print(f"   Output shape: {out3.shape}")
    print(f"   Has BN: {any(isinstance(m, nn.BatchNorm2d) for m in enc3.modules())}")

    print("\n" + "=" * 60)
    print("All encoder tests passed!")
    print("=" * 60)
