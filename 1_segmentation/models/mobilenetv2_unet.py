# -*- coding: utf-8 -*-
"""
MobileNetV2 + U-Net 分割网络定义

特点:
- Encoder: MobileNetV2 (轻量级，适合移动端和边缘设备)
- Decoder: U-Net 风格的跳跃连接和渐进上采样
- 优势: 参数量小 (~3M)，推理速度快，适合部署

参考:
    MobileNetV2: Inverted Residuals and Linear Bottlenecks
    (Sandler et al., CVPR 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class InvertedResidual(nn.Module):
    """MobileNetV2 的 Inverted Residual Block"""

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        hidden_dim = int(round(inp * expand_ratio))

        layers = []
        if expand_ratio != 1:
            # 1x1 pointwise conv
            layers.extend([
                nn.Conv2d(inp, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        layers.extend([
            # 3x3 depthwise conv
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # 1x1 pointwise conv (linear)
            nn.Conv2d(hidden_dim, oup, 1, bias=False),
            nn.BatchNorm2d(oup),
        ])

        self.conv = nn.Sequential(*layers)
        self.use_residual = stride == 1 and inp == oup

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2Encoder(nn.Module):
    """MobileNetV2 Encoder"""

    def __init__(self, width_mult=1.0):
        super().__init__()

        # 标准 MobileNetV2 配置
        # [expand_ratio, out_channels, num_blocks, stride]
        inverted_residual_setting = [
            [1, 16, 1, 1],      # 输出: 16通道,  1/2 尺寸
            [6, 24, 2, 2],      # 输出: 24通道,  1/4 尺寸
            [6, 32, 3, 2],      # 输出: 32通道,  1/8 尺寸
            [6, 64, 4, 2],      # 输出: 64通道,  1/16 尺寸
            [6, 96, 3, 1],      # 输出: 96通道,  1/16 尺寸
            [6, 160, 3, 2],     # 输出: 160通道, 1/32 尺寸
            [6, 320, 1, 1],     # 输出: 320通道, 1/32 尺寸
        ]

        input_channel = 32
        last_channel = 1280

        # 构建层
        self.features = []

        # 第一层
        self.features.append(nn.Sequential(
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True)
        ))

        # Inverted residual blocks
        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                self.features.append(InvertedResidual(input_channel, output_channel, stride, t))
                input_channel = output_channel

        # 最后一层
        self.features.append(nn.Sequential(
            nn.Conv2d(input_channel, last_channel, 1, bias=False),
            nn.BatchNorm2d(last_channel),
            nn.ReLU6(inplace=True)
        ))

        self.features = nn.Sequential(*self.features)

        # 提取特定层的特征用于跳跃连接
        self.stage1 = nn.Sequential(*self.features[:2])     # 1/2, 16通道
        self.stage2 = nn.Sequential(*self.features[2:4])    # 1/4, 24通道
        self.stage3 = nn.Sequential(*self.features[4:7])    # 1/8, 32通道
        self.stage4 = nn.Sequential(*self.features[7:14])   # 1/16, 96通道
        self.stage5 = nn.Sequential(*self.features[14:])    # 1/32, 1280通道

    def forward(self, x):
        # 返回各 stage 的特征用于跳跃连接
        x1 = self.stage1(x)   # 1/2
        x2 = self.stage2(x1)  # 1/4
        x3 = self.stage3(x2)  # 1/8
        x4 = self.stage4(x3)  # 1/16
        x5 = self.stage5(x4)  # 1/32
        return [x1, x2, x3, x4, x5]


class UpConv(nn.Module):
    """上采样卷积块"""

    def __init__(self, in_channels, out_channels, skip_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

        # 跳跃连接后的卷积
        self.conv = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.up(x)

        # 处理尺寸不匹配
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=True)

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class MobileNetV2_UNet(nn.Module):
    """
    MobileNetV2 + U-Net 分割网络

    轻量级分割网络，适合边缘设备部署
    """

    def __init__(self, n_channels=1, n_classes=2, pretrained=True, width_mult=1.0, bilinear=True, **kwargs):
        """
        Args:
            n_channels: 输入通道数 (1 for grayscale, 3 for RGB)
            n_classes: 分割类别数
            pretrained: 是否使用 ImageNet 预训练权重
            width_mult: 宽度乘数 (1.0 为标准，0.5 为轻量版)
            bilinear: 兼容性参数，此模型使用双线性插值上采样
            **kwargs: 其他兼容性参数
        """
        super().__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes

        # 输入适配层
        self.input_adapter = nn.Conv2d(n_channels, 3, kernel_size=1) if n_channels != 3 else None

        # Encoder (MobileNetV2)
        self.encoder = MobileNetV2Encoder(width_mult=width_mult)

        # 计算通道数
        # stage1: 16, stage2: 24, stage3: 32, stage4: 96, stage5: 1280
        c1, c2, c3, c4, c5 = 16, 24, 32, 96, 1280

        # 调整 width_mult
        if width_mult != 1.0:
            c1 = int(c1 * width_mult)
            c2 = int(c2 * width_mult)
            c3 = int(c3 * width_mult)
            c4 = int(c4 * width_mult)
            c5 = int(320 * width_mult) + 960  # 近似

        # Decoder (类似 U-Net)
        self.up1 = UpConv(c5, 256, c4)    # 1/32 -> 1/16
        self.up2 = UpConv(256, 128, c3)   # 1/16 -> 1/8
        self.up3 = UpConv(128, 64, c2)    # 1/8 -> 1/4
        self.up4 = UpConv(64, 32, c1)     # 1/4 -> 1/2

        # 最终上采样和分类
        self.final_up = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)  # 1/2 -> 1/1
        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, n_classes, 1)
        )

        # 加载预训练权重
        if pretrained:
            self._load_pretrained()

        self._initialize_weights()

    def _load_pretrained(self):
        """加载 ImageNet 预训练权重"""
        try:
            from torchvision.models import mobilenet_v2
            pretrained_model = mobilenet_v2(pretrained=True)

            # 复制权重到 encoder
            encoder_dict = self.encoder.state_dict()
            pretrained_dict = pretrained_model.state_dict()

            # 筛选匹配的权重
            filtered_dict = {k: v for k, v in pretrained_dict.items()
                           if k in encoder_dict and v.shape == encoder_dict[k].shape}

            encoder_dict.update(filtered_dict)
            self.encoder.load_state_dict(encoder_dict, strict=False)

            print(f"MobileNetV2_UNet: Loaded {len(filtered_dict)}/{len(encoder_dict)} pretrained weights")

        except Exception as e:
            print(f"MobileNetV2_UNet: Failed to load pretrained weights: {e}")

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input_size = x.shape[2:]

        # 输入适配
        if self.input_adapter is not None:
            x = self.input_adapter(x)

        # Encoder
        skips = self.encoder(x)
        x1, x2, x3, x4, x5 = skips

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # 最终上采样和分类
        x = self.final_up(x)

        # 确保输出尺寸匹配输入
        if x.shape[-2:] != input_size:
            x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)

        x = self.final_conv(x)

        return x


# 模型配置
MODEL_CONFIG = {
    'name': 'MobileNetV2_UNet',
    'description': 'Lightweight U-Net with MobileNetV2 encoder for edge deployment',
    'variants': ['standard', 'lite'],
    'default_variant': 'standard',
    'paper': 'MobileNetV2: Inverted Residuals and Linear Bottlenecks (CVPR 2018)',
    'parameters': {
        'n_channels': '输入通道数 (1 for grayscale, 3 for RGB)',
        'n_classes': '分割类别数',
        'pretrained': '是否使用 ImageNet 预训练权重',
        'width_mult': '宽度乘数 (1.0=标准, 0.5=轻量版)'
    }
}


if __name__ == '__main__':
    """测试 MobileNetV2_UNet"""
    print("=" * 60)
    print("Testing MobileNetV2_UNet Models")
    print("=" * 60)

    # 测试输入
    x = torch.randn(2, 1, 256, 256)

    # 测试标准版
    print("\nTesting MobileNetV2_UNet (standard)...")
    model = MobileNetV2_UNet(n_channels=1, n_classes=2, pretrained=False)
    model.eval()
    with torch.no_grad():
        output = model(x)
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters:   {total_params:,}")
    assert output.shape == (2, 2, 256, 256)
    print("  [OK] Output shape correct!")

    # 测试轻量版
    print("\nTesting MobileNetV2_UNet (lite, width_mult=0.5)...")
    model = MobileNetV2_UNet(n_channels=1, n_classes=2, pretrained=False, width_mult=0.5)
    model.eval()
    with torch.no_grad():
        output = model(x)
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters:   {total_params:,}")
    assert output.shape == (2, 2, 256, 256)
    print("  [OK] Output shape correct!")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
