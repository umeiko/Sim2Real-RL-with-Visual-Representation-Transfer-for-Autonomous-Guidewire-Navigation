# -*- coding: utf-8 -*-
"""
DeepLabV3+ 分割网络定义

特点:
- Encoder: ResNet-50/101 或 MobileNetV2
- ASPP (Atrous Spatial Pyramid Pooling): 多尺度特征提取
- Decoder: 融合低层细节特征

参考:
    Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation
    (Chen et al., ECCV 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling 模块
    使用不同 dilated rate 的卷积捕获多尺度上下文
    """

    def __init__(self, in_channels, out_channels=256, rates=[6, 12, 18]):
        super().__init__()

        # 1x1 卷积
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 3x3 空洞卷积，不同 dilated rate
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[0], dilation=rates[0], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[1], dilation=rates[1], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=rates[2], dilation=rates[2], bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 全局平均池化分支
        self.branch5 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # 融合所有分支
        self.conv_cat = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5)
        )

    def forward(self, x):
        size = x.shape[2:]

        # 各分支前向传播
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        # 全局池化分支需要上采样回原尺寸
        x5 = self.branch5(x)
        x5 = F.interpolate(x5, size=size, mode='bilinear', align_corners=True)

        # 拼接所有分支
        x_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)

        return self.conv_cat(x_cat)


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ 分割网络

    支持两种 backbone:
    - resnet50: 精度更高，参数量大 (~40M)
    - mobilenetv2: 轻量级，速度快 (~5M)
    """

    def __init__(self, n_channels=1, n_classes=2, backbone='resnet50', pretrained=True, output_stride=16, bilinear=True, **kwargs):
        """
        Args:
            n_channels: 输入通道数
            n_classes: 分割类别数
            backbone: 'resnet50' 或 'mobilenetv2'
            pretrained: 是否使用 ImageNet 预训练权重
            output_stride: 输出步长 (8 或 16)，越小特征图越大
            bilinear: 兼容性参数，DeepLabV3+ 使用双线性插值上采样
            **kwargs: 其他兼容性参数
        """
        super().__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.backbone_name = backbone
        self.output_stride = output_stride

        # 输入适配层
        self.input_adapter = nn.Conv2d(n_channels, 3, kernel_size=1) if n_channels != 3 else None

        # Encoder (Backbone)
        if backbone == 'resnet50':
            self._make_resnet_encoder(pretrained)
            low_level_channels = 256
            encoder_channels = 2048
        elif backbone == 'mobilenetv2':
            self._make_mobilenet_encoder(pretrained)
            low_level_channels = 24
            encoder_channels = 320
        else:
            raise ValueError(f"Unknown backbone: {backbone}. Choose from 'resnet50' or 'mobilenetv2'")

        # ASPP 模块
        if output_stride == 16:
            self.aspp = ASPP(encoder_channels, 256, rates=[6, 12, 18])
        elif output_stride == 8:
            self.aspp = ASPP(encoder_channels, 256, rates=[12, 24, 36])
        else:
            raise ValueError("output_stride must be 8 or 16")

        # 低层特征投影
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),

            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

        # 分类头
        self.classifier = nn.Conv2d(256, n_classes, 1)

        self._initialize_weights()

    def _make_resnet_encoder(self, pretrained):
        """创建 ResNet-50 Encoder"""
        resnet = models.resnet50(pretrained=pretrained)

        # 修改 conv1 以适应我们的输入（后续有 adapter）
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # 输出: 256通道, 1/4 尺寸
        self.layer2 = resnet.layer2  # 输出: 512通道, 1/8 尺寸
        self.layer3 = resnet.layer3  # 输出: 1024通道, 1/16 尺寸
        self.layer4 = resnet.layer4  # 输出: 2048通道, 1/32 尺寸

        # 根据 output_stride 修改 layer3 和 layer4 的空洞率
        if self.output_stride == 8:
            # 需要进一步下采样，使用 dilated convolution
            self._make_layer_dilated(self.layer3, stride=1, dilation=2)
            self._make_layer_dilated(self.layer4, stride=1, dilation=4)
        elif self.output_stride == 16:
            self._make_layer_dilated(self.layer4, stride=1, dilation=2)

    def _make_mobilenet_encoder(self, pretrained):
        """创建 MobileNetV2 Encoder"""
        from torchvision.models import mobilenet_v2
        mobilenet = mobilenet_v2(pretrained=pretrained)

        # 提取特征层
        self.conv1 = mobilenet.features[0]  # Conv + BN + ReLU6
        self.layer1 = mobilenet.features[1:4]  # InvertedResidual, 输出 24通道
        self.layer2 = mobilenet.features[4:7]  # InvertedResidual, 输出 32通道
        self.layer3 = mobilenet.features[7:14]  # InvertedResidual, 输出 96通道
        self.layer4 = mobilenet.features[14:18]  # InvertedResidual, 输出 320通道

        self.bn1 = nn.Identity()
        self.relu = nn.Identity()
        self.maxpool = nn.Identity()

    def _make_layer_dilated(self, layer, stride, dilation):
        """将 layer 中的 stride 改为 dilation，保持空间分辨率"""
        for block in layer:
            if hasattr(block, 'conv2'):
                # 修改主卷积层的 stride 和 dilation
                block.conv2.stride = (stride, stride)
                block.conv2.dilation = (dilation, dilation)
                block.conv2.padding = (dilation, dilation)

            # 处理 Bottleneck 结构的 downsample
            if hasattr(block, 'downsample') and block.downsample is not None:
                # 将 stride=2 的 downsample 改为 stride=1
                for m in block.downsample.modules():
                    if isinstance(m, nn.Conv2d):
                        m.stride = (1, 1)

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input_size = x.shape[2:]

        # 输入适配
        if self.input_adapter is not None:
            x = self.input_adapter(x)

        # Encoder
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 提取低层特征 (用于 decoder)
        x_low = self.layer1(x)

        # 继续 Encoder
        x = self.layer2(x_low)
        x = self.layer3(x)
        x = self.layer4(x)

        # ASPP
        x = self.aspp(x)

        # Decoder
        # 1. 上采样 ASPP 输出到与 x_low 相同尺寸
        target_size = x_low.shape[2:]
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=True)

        # 2. 处理低层特征
        x_low = self.low_level_conv(x_low)

        # 3. 再次确保尺寸匹配（防止不同 backbone 的尺寸差异）
        if x.shape[-2:] != x_low.shape[-2:]:
            x = F.interpolate(x, size=x_low.shape[2:], mode='bilinear', align_corners=True)

        # 4. 拼接并解码
        x = torch.cat([x, x_low], dim=1)
        x = self.decoder(x)

        # 5. 上采样到原图尺寸
        x = self.classifier(x)
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)

        return x


# 模型配置
MODEL_CONFIG = {
    'name': 'DeepLabV3+',
    'description': 'DeepLabV3+ with ASPP and decoder, supports ResNet50 and MobileNetV2 backbone',
    'backbones': ['resnet50', 'mobilenetv2'],
    'default_backbone': 'resnet50',
    'paper': 'Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (ECCV 2018)',
    'parameters': {
        'n_channels': '输入通道数 (1 for grayscale, 3 for RGB)',
        'n_classes': '分割类别数',
        'backbone': '骨干网络 (resnet50/mobilenetv2)',
        'pretrained': '是否使用 ImageNet 预训练权重',
        'output_stride': '输出步长 (8 or 16)'
    }
}


if __name__ == '__main__':
    """测试 DeepLabV3+"""
    print("=" * 60)
    print("Testing DeepLabV3+ Models")
    print("=" * 60)

    # 测试输入
    x = torch.randn(2, 1, 256, 256)

    # 测试 ResNet50 backbone
    print("\nTesting DeepLabV3+ with ResNet50 backbone...")
    model = DeepLabV3Plus(n_channels=1, n_classes=2, backbone='resnet50', pretrained=False)
    model.eval()
    with torch.no_grad():
        output = model(x)
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters:   {total_params:,}")
    assert output.shape == (2, 2, 256, 256)
    print("  [OK] Output shape correct!")

    # 测试 MobileNetV2 backbone
    print("\nTesting DeepLabV3+ with MobileNetV2 backbone...")
    model = DeepLabV3Plus(n_channels=1, n_classes=2, backbone='mobilenetv2', pretrained=False)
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
