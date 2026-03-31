# -*- coding: utf-8 -*-
"""
轻量级FCN (FCN-Lite) 分割网络定义

基于轻量级Backbone，参数量与U-Net相当 (~17M)
支持 FCN-32s, FCN-16s, FCN-8s 三种变体

相比标准FCN (VGG backbone, ~134M参数):
- 使用更少的通道数
- 减小全卷积层尺寸
- 保持FCN的多尺度融合能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LiteBackbone(nn.Module):
    """轻量级Backbone，参数量约为VGG的1/8"""

    def __init__(self, base_channels=32):
        super().__init__()
        self.base_channels = base_channels

        # Block 1: 256x256 -> 128x128
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2: 128x128 -> 64x64
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 3: 64x64 -> 32x32
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 4: 32x32 -> 16x16
        self.conv4 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 8, base_channels * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 5: 16x16 -> 8x8
        self.conv5 = nn.Sequential(
            nn.Conv2d(base_channels * 8, base_channels * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 8, base_channels * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Fully Convolutional layers (轻量级)
        self.fc6 = nn.Sequential(
            nn.Conv2d(base_channels * 8, base_channels * 16, kernel_size=7, padding=3),
            nn.BatchNorm2d(base_channels * 16),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.3)
        )

        self.fc7 = nn.Sequential(
            nn.Conv2d(base_channels * 16, base_channels * 16, kernel_size=1),
            nn.BatchNorm2d(base_channels * 16),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.3)
        )

    def forward(self, x):
        """
        Returns:
            x7: fc7 输出 (8x8)
            x4: pool4 输出 (16x16)
            x3: pool3 输出 (32x32)
        """
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x5 = self.conv5(x4)

        x6 = self.fc6(x5)
        x7 = self.fc7(x6)

        return x7, x4, x3


class FCN_Lite(nn.Module):
    """
    轻量级FCN分割网络

    参数量对比:
    - FCN (VGG16 backbone): ~134M
    - FCN-Lite (base=32):   ~15M (与U-Net相当)
    - FCN-Lite (base=16):   ~4M  (更轻量)

    支持三种变体:
    - fcn32s: 只使用fc7输出，上采样32倍
    - fcn16s: 融合fc7(8x)和pool4(16x)，上采样16倍
    - fcn8s:  融合fc7(8x), pool4(16x)和pool3(32x)，上采样8倍 (默认)
    """

    def __init__(self, n_channels=1, n_classes=2, variant='fcn8s', base_channels=32, bilinear=True, **kwargs):
        """
        Args:
            n_channels: 输入通道数 (1 for grayscale, 3 for RGB)
            n_classes: 分割类别数
            variant: 'fcn32s', 'fcn16s', or 'fcn8s'
            base_channels: 基础通道数 (默认32，可选16/24/32/48)
            bilinear: 兼容性参数，FCN-Lite使用插值上采样，此参数被忽略
            **kwargs: 其他兼容性参数
        """
        super().__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.variant = variant.lower()
        self.base_channels = base_channels

        # Backbone
        self.backbone = LiteBackbone(base_channels=base_channels)

        # 从fc7到分类分数的卷积
        self.score_fr = nn.Conv2d(base_channels * 16, n_classes, kernel_size=1)

        # 从pool4到分类分数的卷积 (用于fcn16s和fcn8s)
        self.score_pool4 = nn.Conv2d(base_channels * 8, n_classes, kernel_size=1)

        # 从pool3到分类分数的卷积 (用于fcn8s)
        self.score_pool3 = nn.Conv2d(base_channels * 4, n_classes, kernel_size=1)

        # 输入适配层
        self.input_adapter = nn.Conv2d(n_channels, 3, kernel_size=1) if n_channels != 3 else None

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """He初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, n_channels, H, W]
        Returns:
            分割logits [B, n_classes, H, W]
        """
        input_size = x.size()[2:]

        # 输入适配
        if self.input_adapter is not None:
            x = self.input_adapter(x)

        # Backbone前向传播
        x7, x4, x3 = self.backbone(x)

        # 从fc7生成分类分数
        score_fr = self.score_fr(x7)

        if self.variant == 'fcn32s':
            # FCN-32s: 直接上采样32倍
            out = F.interpolate(score_fr, size=input_size, mode='bilinear', align_corners=True)

        elif self.variant == 'fcn16s':
            # FCN-16s: 融合pool4和fc7
            score_pool4 = self.score_pool4(x4)

            # 将fc7输出上采样2倍，与pool4相加
            score_fr_upsampled = F.interpolate(score_fr, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused = score_fr_upsampled + score_pool4

            # 上采样16倍到原图大小
            out = F.interpolate(fused, size=input_size, mode='bilinear', align_corners=True)

        elif self.variant == 'fcn8s':
            # FCN-8s: 融合pool3, pool4和fc7
            score_pool4 = self.score_pool4(x4)
            score_pool3 = self.score_pool3(x3)

            # 第一步: fc7上采样2x，与pool4相加
            score_fr_2x = F.interpolate(score_fr, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused_16 = score_fr_2x + score_pool4

            # 第二步: 结果上采样2x，与pool3相加
            fused_16_2x = F.interpolate(fused_16, size=x3.size()[2:], mode='bilinear', align_corners=True)
            fused_8 = fused_16_2x + score_pool3

            # 上采样8倍到原图大小
            out = F.interpolate(fused_8, size=input_size, mode='bilinear', align_corners=True)

        else:
            raise ValueError(f"Unknown FCN variant: {self.variant}. Choose from 'fcn32s', 'fcn16s', 'fcn8s'")

        return out


class FCN_Lite_Tiny(nn.Module):
    """
    超轻量级FCN (Tiny版本) - 适合边缘设备
    参数量约 1-2M
    """

    def __init__(self, n_channels=1, n_classes=2, variant='fcn8s', base_channels=16, bilinear=True, **kwargs):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.variant = variant.lower()
        # base_channels 和 bilinear 为兼容性参数，Tiny版本使用固定base=16

        base = 16  # 更小的基础通道数

        # 简化的Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
            nn.Conv2d(base*2, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(base*2, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
            nn.Conv2d(base*4, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(base*4, base*8, 3, padding=1), nn.BatchNorm2d(base*8), nn.ReLU(inplace=True),
            nn.Conv2d(base*8, base*8, 3, padding=1), nn.BatchNorm2d(base*8), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.enc5 = nn.Sequential(
            nn.Conv2d(base*8, base*8, 3, padding=1), nn.BatchNorm2d(base*8), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # 简化的FC层
        self.fc = nn.Sequential(
            nn.Conv2d(base*8, base*16, 3, padding=1),
            nn.BatchNorm2d(base*16),
            nn.ReLU(inplace=True),
        )

        # Score层
        self.score_fc = nn.Conv2d(base*16, n_classes, 1)
        self.score_p4 = nn.Conv2d(base*8, n_classes, 1)
        self.score_p3 = nn.Conv2d(base*4, n_classes, 1)

        self.input_adapter = nn.Conv2d(n_channels, 3, kernel_size=1) if n_channels != 3 else None
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input_size = x.size()[2:]

        if self.input_adapter is not None:
            x = self.input_adapter(x)

        # Encoder
        x1 = self.enc1(x)   # 128
        x2 = self.enc2(x1)  # 64
        x3 = self.enc3(x2)  # 32
        x4 = self.enc4(x3)  # 16
        x5 = self.enc5(x4)  # 8

        # FC
        fc = self.fc(x5)
        score_fc = self.score_fc(fc)

        if self.variant == 'fcn32s':
            out = F.interpolate(score_fc, size=input_size, mode='bilinear', align_corners=True)
        elif self.variant == 'fcn16s':
            score_p4 = self.score_p4(x4)
            score_fc_up = F.interpolate(score_fc, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused = score_fc_up + score_p4
            out = F.interpolate(fused, size=input_size, mode='bilinear', align_corners=True)
        else:  # fcn8s
            score_p4 = self.score_p4(x4)
            score_p3 = self.score_p3(x3)

            score_fc_2x = F.interpolate(score_fc, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused_16 = score_fc_2x + score_p4

            fused_16_2x = F.interpolate(fused_16, size=x3.size()[2:], mode='bilinear', align_corners=True)
            fused_8 = fused_16_2x + score_p3

            out = F.interpolate(fused_8, size=input_size, mode='bilinear', align_corners=True)

        return out


# 模型配置信息
MODEL_CONFIG = {
    'name': 'FCN-Lite',
    'description': '轻量级FCN，参数量与U-Net相当',
    'variants': {
        'fcn_lite': {
            'description': '标准轻量版 (~15M参数)',
            'params': {'base_channels': 32}
        },
        'fcn_lite_small': {
            'description': '小型版 (~8M参数)',
            'params': {'base_channels': 24}
        },
        'fcn_lite_tiny': {
            'description': '超轻量版 (~1.5M参数)',
            'params': {}
        }
    },
    'default_variant': 'fcn_lite',
}


# 为get_model函数提供统一接口
def create_fcn_lite(n_channels=1, n_classes=2, variant='fcn8s', base_channels=32, bilinear=True, **kwargs):
    """创建FCN-Lite模型"""
    return FCN_Lite(n_channels=n_channels, n_classes=n_classes,
                    variant=variant, base_channels=base_channels, bilinear=bilinear, **kwargs)


def create_fcn_lite_tiny(n_channels=1, n_classes=2, variant='fcn8s', bilinear=True, **kwargs):
    """创建FCN-Lite-Tiny模型"""
    return FCN_Lite_Tiny(n_channels=n_channels, n_classes=n_classes, variant=variant, bilinear=bilinear, **kwargs)


if __name__ == '__main__':
    """测试FCN-Lite模型"""
    print("=" * 60)
    print("Testing FCN-Lite Models")
    print("=" * 60)

    x = torch.randn(2, 1, 256, 256)

    # 测试不同配置
    configs = [
        ('FCN-Lite-Tiny', lambda: FCN_Lite_Tiny(n_channels=1, n_classes=2, variant='fcn8s')),
        ('FCN-Lite-Small (base=24)', lambda: FCN_Lite(n_channels=1, n_classes=2, variant='fcn8s', base_channels=24)),
        ('FCN-Lite (base=32)', lambda: FCN_Lite(n_channels=1, n_classes=2, variant='fcn8s', base_channels=32)),
    ]

    print(f"\n{'Model':<30} {'Params':>12} {'Output Shape':<25}")
    print("-" * 70)

    for name, model_fn in configs:
        model = model_fn()
        params = sum(p.numel() for p in model.parameters())
        output = model(x)

        print(f"{name:<30} {params:>12,}  {str(output.shape):<25}")

        # 验证输出尺寸
        assert output.shape == (2, 2, 256, 256), f"Output shape mismatch: {output.shape}"

    print("-" * 70)

    # 对比标准FCN
    from fcn import FCN
    fcn_model = FCN(n_channels=1, n_classes=2, variant='fcn8s', pretrained=False)
    fcn_params = sum(p.numel() for p in fcn_model.parameters())
    print(f"{'FCN (VGG16)':<30} {fcn_params:>12,}  (对比用)")

    # 对比U-Net
    from unet import UNet
    unet_model = UNet(n_channels=1, n_classes=2, bilinear=True)
    unet_params = sum(p.numel() for p in unet_model.parameters())
    print(f"{'U-Net':<30} {unet_params:>12,}  (对比用)")

    print("=" * 60)
    print("All tests passed!")
    print("=" * 60)
