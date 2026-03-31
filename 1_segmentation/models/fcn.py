# -*- coding: utf-8 -*-
"""
FCN (Fully Convolutional Network) 分割网络定义

基于 VGG  Backbone，支持 FCN-32s, FCN-16s, FCN-8s
默认使用 FCN-8s，具有较好的分割精度

参考:
    Fully Convolutional Networks for Semantic Segmentation
    (Long et al., CVPR 2015)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGBackbone(nn.Module):
    """VGG16 Backbone，用于 FCN"""

    def __init__(self):
        super().__init__()

        # Block 1: 256x256 -> 128x128
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2: 128x128 -> 64x64
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 3: 64x64 -> 32x32
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 4: 32x32 -> 16x16
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 5: 16x16 -> 8x8
        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Fully Convolutional layers
        self.fc6 = nn.Sequential(
            nn.Conv2d(512, 4096, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5)
        )

        self.fc7 = nn.Sequential(
            nn.Conv2d(4096, 4096, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5)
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


class FCN(nn.Module):
    """
    Fully Convolutional Network for Semantic Segmentation

    支持三种变体:
    - fcn32s: 只使用 fc7 输出，上采样 32 倍
    - fcn16s: 融合 fc7(8x) 和 pool4(16x)，上采样 16 倍
    - fcn8s:  融合 fc7(8x), pool4(16x) 和 pool3(32x)，上采样 8 倍 (默认)
    """

    def __init__(self, n_channels=1, n_classes=2, variant='fcn8s', pretrained=True):
        """
        Args:
            n_channels: 输入通道数 (1 for grayscale, 3 for RGB)
            n_classes: 分割类别数
            variant: 'fcn32s', 'fcn16s', or 'fcn8s'
            pretrained: 是否使用 ImageNet 预训练权重 (backbone)
        """
        super().__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.variant = variant.lower()

        # Backbone
        self.backbone = VGGBackbone()

        # 从 fc7 到分类分数的卷积
        self.score_fr = nn.Conv2d(4096, n_classes, kernel_size=1)

        # 从 pool4 到分类分数的卷积 (用于 fcn16s 和 fcn8s)
        self.score_pool4 = nn.Conv2d(512, n_classes, kernel_size=1)

        # 从 pool3 到分类分数的卷积 (用于 fcn8s)
        self.score_pool3 = nn.Conv2d(256, n_classes, kernel_size=1)

        # 输入适配层 (将灰度图转为 3 通道，如果需要)
        self.input_adapter = nn.Conv2d(n_channels, 3, kernel_size=1) if n_channels != 3 else None

        # 初始化权重
        self._initialize_weights()

        # 尝试加载预训练权重
        if pretrained:
            self._load_pretrained_backbone()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _load_pretrained_backbone(self):
        """加载 VGG16 预训练权重"""
        try:
            import torchvision.models as models

            # 加载 VGG16 预训练模型
            vgg16 = models.vgg16(pretrained=True)

            # 复制卷积层权重
            features_mapping = [
                (self.backbone.conv1, vgg16.features[0:4]),
                (self.backbone.conv2, vgg16.features[5:9]),
                (self.backbone.conv3, vgg16.features[10:16]),
                (self.backbone.conv4, vgg16.features[17:23]),
                (self.backbone.conv5, vgg16.features[24:30]),
            ]

            for backbone_module, vgg_features in features_mapping:
                backbone_layers = [m for m in backbone_module.modules() if isinstance(m, nn.Conv2d)]
                vgg_layers = [m for m in vgg_features if isinstance(m, nn.Conv2d)]

                for backbone_layer, vgg_layer in zip(backbone_layers, vgg_layers):
                    backbone_layer.weight.data = vgg_layer.weight.data.clone()
                    if backbone_layer.bias is not None and vgg_layer.bias is not None:
                        backbone_layer.bias.data = vgg_layer.bias.data.clone()

            # 复制 fc6 和 fc7 的权重
            self.backbone.fc6[0].weight.data = vgg16.classifier[0].weight.data.view(
                self.backbone.fc6[0].weight.size()
            ).clone()
            self.backbone.fc6[0].bias.data = vgg16.classifier[0].bias.data.clone()

            self.backbone.fc7[0].weight.data = vgg16.classifier[3].weight.data.view(
                self.backbone.fc7[0].weight.size()
            ).clone()
            self.backbone.fc7[0].bias.data = vgg16.classifier[3].bias.data.clone()

            print("FCN: Loaded VGG16 pretrained weights")

        except Exception as e:
            print(f"FCN: Failed to load pretrained weights: {e}")
            print("FCN: Training from scratch")

    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, n_channels, H, W]
        Returns:
            分割 logits [B, n_classes, H, W]
        """
        input_size = x.size()[2:]

        # 输入适配 (如果需要)
        if self.input_adapter is not None:
            x = self.input_adapter(x)

        # Backbone 前向传播
        x7, x4, x3 = self.backbone(x)

        # 从 fc7 生成分类分数
        score_fr = self.score_fr(x7)

        if self.variant == 'fcn32s':
            # FCN-32s: 直接上采样 32 倍
            out = F.interpolate(score_fr, size=input_size, mode='bilinear', align_corners=True)

        elif self.variant == 'fcn16s':
            # FCN-16s: 融合 pool4 和 fc7
            score_pool4 = self.score_pool4(x4)

            # 将 fc7 输出上采样 2 倍，与 pool4 相加
            score_fr_upsampled = F.interpolate(score_fr, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused = score_fr_upsampled + score_pool4

            # 上采样 16 倍到原图大小
            out = F.interpolate(fused, size=input_size, mode='bilinear', align_corners=True)

        elif self.variant == 'fcn8s':
            # FCN-8s: 融合 pool3, pool4 和 fc7
            score_pool4 = self.score_pool4(x4)
            score_pool3 = self.score_pool3(x3)

            # 第一步: fc7 上采样 2x，与 pool4 相加
            score_fr_2x = F.interpolate(score_fr, size=x4.size()[2:], mode='bilinear', align_corners=True)
            fused_16 = score_fr_2x + score_pool4

            # 第二步: 结果上采样 2x，与 pool3 相加
            fused_16_2x = F.interpolate(fused_16, size=x3.size()[2:], mode='bilinear', align_corners=True)
            fused_8 = fused_16_2x + score_pool3

            # 上采样 8 倍到原图大小
            out = F.interpolate(fused_8, size=input_size, mode='bilinear', align_corners=True)

        else:
            raise ValueError(f"Unknown FCN variant: {self.variant}. Choose from 'fcn32s', 'fcn16s', 'fcn8s'")

        return out


# 模型配置信息
MODEL_CONFIG = {
    'name': 'FCN',
    'description': 'Fully Convolutional Network with VGG16 backbone',
    'variants': ['fcn8s', 'fcn16s', 'fcn32s'],
    'default_variant': 'fcn8s',
    'paper': 'Fully Convolutional Networks for Semantic Segmentation (CVPR 2015)',
    'parameters': {
        'n_channels': '输入通道数 (1 for grayscale, 3 for RGB)',
        'n_classes': '分割类别数',
        'variant': 'FCN 变体 (fcn8s/fcn16s/fcn32s)',
        'pretrained': '是否使用 ImageNet 预训练权重'
    }
}


# 为 get_model 函数提供统一接口
def create_fcn(n_channels=1, n_classes=2, variant='fcn8s', pretrained=False, **kwargs):
    """
    创建 FCN 模型的统一接口

    Args:
        n_channels: 输入通道数
        n_classes: 输出类别数
        variant: FCN 变体 ('fcn8s', 'fcn16s', 'fcn32s')
        pretrained: 是否使用预训练权重
        **kwargs: 其他参数 (忽略)
    """
    return FCN(n_channels=n_channels, n_classes=n_classes,
               variant=variant, pretrained=pretrained)


if __name__ == '__main__':
    """测试 FCN 模型"""
    print("=" * 60)
    print("Testing FCN Models")
    print("=" * 60)

    # 测试输入 (batch=2, channels=1, height=256, width=256)
    x = torch.randn(2, 1, 256, 256)

    for variant in ['fcn32s', 'fcn16s', 'fcn8s']:
        print(f"\nTesting {variant}...")
        model = FCN(n_channels=1, n_classes=2, variant=variant, pretrained=False)

        # 前向传播
        output = model(x)

        print(f"  Input shape:  {x.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Parameters:   {sum(p.numel() for p in model.parameters()):,}")

        # 验证输出尺寸
        assert output.shape == (2, 2, 256, 256), f"Output shape mismatch: {output.shape}"
        print(f"  ✓ Output shape matches input size")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
