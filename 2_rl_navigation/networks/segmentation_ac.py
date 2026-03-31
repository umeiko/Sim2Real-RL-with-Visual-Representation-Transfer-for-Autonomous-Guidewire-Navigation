# -*- coding: utf-8 -*-
"""
基于预训练分割网络的 Actor-Critic 决策网络

兼容 guide-sim 的 train_mp.py，支持从 segmentation_project 的预训练权重加载
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加 bridge 路径以导入 build_actor_critic 模块
# 在开源版本目录结构中，bridge/ 与 2_rl_navigation/ 同级
CURRENT_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
RL_NAV_DIR = os.path.join(CURRENT_FILE_DIR, '..')
PROJECT_ROOT = os.path.join(RL_NAV_DIR, '..')

# 尝试从 bridge/ 目录导入（开源版本结构）
BRIDGE_PATH = os.path.join(PROJECT_ROOT, 'bridge')
BRIDGE_PATH = os.path.normpath(os.path.abspath(BRIDGE_PATH))

# 向后兼容：也尝试从 segmentation_project 导入（旧结构）
SEGMENTATION_PROJECT_PATH = os.path.join(PROJECT_ROOT, 'segmentation_project')
SEGMENTATION_PROJECT_PATH = os.path.normpath(os.path.abspath(SEGMENTATION_PROJECT_PATH))

# 优先从开源版本的 bridge/ 目录导入
if os.path.exists(BRIDGE_PATH):
    if BRIDGE_PATH not in sys.path:
        sys.path.insert(0, BRIDGE_PATH)

# 向后兼容：也尝试从 segmentation_project 导入（旧结构）
if os.path.exists(SEGMENTATION_PROJECT_PATH):
    if SEGMENTATION_PROJECT_PATH not in sys.path:
        sys.path.insert(0, SEGMENTATION_PROJECT_PATH)
    # 添加 segmentation_project/build_actor_critic 到路径
    BUILD_AC_PATH = os.path.join(SEGMENTATION_PROJECT_PATH, 'build_actor_critic')
    if os.path.exists(BUILD_AC_PATH) and BUILD_AC_PATH not in sys.path:
        sys.path.insert(0, BUILD_AC_PATH)

try:
    from full_network import EncoderActorCritic
    from checkpoint_loader import load_model_with_checkpoint
    SEG_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"[WARNING] Could not import segmentation modules: {e}")
    print(f"[WARNING] Segmentation AC networks will not be available")
    print(f"[WARNING] Tried paths: {SEGMENTATION_PROJECT_PATH}")
    SEG_MODULES_AVAILABLE = False


def replace_bn_with_identity(module: nn.Module):
    """递归移除所有 BatchNorm 层"""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm1d)):
            setattr(module, name, nn.Identity())
        else:
            replace_bn_with_identity(child)


class BaseSegACNetwork(nn.Module):
    """
    基于分割网络的 Actor-Critic 基类

    接口兼容 guide-sim 的 Agent 类
    """
    def __init__(self, encoder_type, input_channels=1, act_num=5,
                 hidden_dim=2048, use_aux_layer=True, encoder_params=None,
                 checkpoint_path=None, load_encoder_only=True):
        """
        Args:
            encoder_type: 编码器类型 ('unet', 'fcn_lite', 'mobilenetv2', 'deeplabv3plus')
            input_channels: 输入通道数（默认1，灰度图像）
            act_num: 动作空间维度
            hidden_dim: Actor-Critic 隐藏层维度
            use_aux_layer: 是否使用辅助层
            encoder_params: 编码器特定参数
            checkpoint_path: 预训练权重路径（None则不加载）
            load_encoder_only: 是否只加载编码器权重
        """
        super().__init__()

        if not SEG_MODULES_AVAILABLE:
            raise RuntimeError("Segmentation modules not available. "
                               "Please ensure segmentation_project is in the correct location.")

        self.input_shape = (input_channels, 256, 256)
        self.encoder_type = encoder_type
        self.act_num = act_num

        # 创建 EncoderActorCritic 网络
        encoder_params = encoder_params or {}

        # 如果输入通道不是1，需要修改编码器的第一个卷积层
        self.ac_network = EncoderActorCritic(
            encoder_type=encoder_type,
            action_dim=act_num,
            hidden_dim=hidden_dim,
            encoder_params=encoder_params,
            use_aux_layer=use_aux_layer
        )

        # 修改第一个卷积层以适配输入通道数
        if input_channels != 1:
            self._adapt_input_channels(input_channels)

        # 加载预训练权重（如果提供）
        if checkpoint_path is not None:
            self.load_checkpoint(checkpoint_path, load_encoder_only)
        else:
            # 尝试自动从 checkpoints 目录加载
            self._try_auto_load()

    def _adapt_input_channels(self, input_channels):
        """修改编码器的第一个卷积层以适配输入通道数"""
        encoder = self.ac_network.encoder

        if self.encoder_type == 'unet':
            # U-Net 的 inc 模块包含第一个卷积
            first_conv = encoder.inc.double_conv[0]
            if first_conv.in_channels != input_channels:
                new_conv = nn.Conv2d(
                    input_channels, first_conv.out_channels,
                    kernel_size=first_conv.kernel_size,
                    stride=first_conv.stride,
                    padding=first_conv.padding,
                    bias=first_conv.bias is not None
                )
                encoder.inc.double_conv[0] = new_conv

        elif self.encoder_type == 'fcn_lite':
            # FCN-Lite 的 backbone 第一个卷积
            first_conv = encoder.backbone[0]
            if first_conv.in_channels != input_channels:
                new_conv = nn.Conv2d(
                    input_channels, first_conv.out_channels,
                    kernel_size=first_conv.kernel_size,
                    stride=first_conv.stride,
                    padding=first_conv.padding,
                    bias=first_conv.bias is not None
                )
                encoder.backbone[0] = new_conv

        elif self.encoder_type == 'mobilenetv2':
            # MobileNetV2 的 features[0] 是第一个卷积
            first_conv = encoder.features[0][0]
            if first_conv.in_channels != input_channels:
                new_conv = nn.Conv2d(
                    input_channels, first_conv.out_channels,
                    kernel_size=first_conv.kernel_size,
                    stride=first_conv.stride,
                    padding=first_conv.padding,
                    bias=first_conv.bias is not None
                )
                encoder.features[0][0] = new_conv

        elif self.encoder_type == 'deeplabv3plus':
            # DeepLabV3+ 的 conv1
            if hasattr(encoder, 'conv1'):
                first_conv = encoder.conv1
                if first_conv.in_channels != input_channels:
                    new_conv = nn.Conv2d(
                        input_channels, first_conv.out_channels,
                        kernel_size=first_conv.kernel_size,
                        stride=first_conv.stride,
                        padding=first_conv.padding,
                        bias=first_conv.bias is not None
                    )
                    encoder.conv1 = new_conv

    def _try_auto_load(self):
        """尝试从默认的 checkpoints 目录自动加载权重"""
        try:
            # 开源版本：从 1_segmentation/checkpoints 加载
            default_checkpoint_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                '..', '..', '1_segmentation', 'checkpoints'
            )
            default_checkpoint_dir = os.path.normpath(os.path.abspath(default_checkpoint_dir))

            # 向后兼容：也尝试 segmentation_project/checkpoints
            fallback_checkpoint_dir = os.path.join(SEGMENTATION_PROJECT_PATH, 'checkpoints') \
                if os.path.exists(SEGMENTATION_PROJECT_PATH) else None

            # 选择存在的目录
            checkpoint_dir = None
            if os.path.exists(default_checkpoint_dir):
                checkpoint_dir = default_checkpoint_dir
                print(f"[INFO] Using checkpoint directory: {checkpoint_dir}")
            elif fallback_checkpoint_dir and os.path.exists(fallback_checkpoint_dir):
                checkpoint_dir = fallback_checkpoint_dir
                print(f"[INFO] Using fallback checkpoint directory: {checkpoint_dir}")

            if checkpoint_dir:
                print(f"[INFO] Trying to auto-load checkpoint for {self.encoder_type} "
                      f"from {checkpoint_dir}")
                self.ac_network, info = load_model_with_checkpoint(
                    self.ac_network,
                    self.encoder_type,
                    checkpoint_dir=checkpoint_dir,
                    load_encoder_only=True
                )
                if info['checkpoint_path']:
                    print(f"[INFO] Auto-loaded checkpoint: {info['checkpoint_path']}")
                    print(f"[INFO] Matched layers: {info['matched_keys']}/{info['total_keys']}")
                else:
                    print(f"[WARNING] No checkpoint found for {self.encoder_type}")
            else:
                print(f"[WARNING] No checkpoint directory found. Checked: {default_checkpoint_dir}")
        except Exception as e:
            print(f"[WARNING] Auto-load checkpoint failed: {e}")

    def load_checkpoint(self, checkpoint_path, load_encoder_only=True):
        """加载指定路径的检查点"""
        from checkpoint_loader import load_pretrained_weights

        if not os.path.exists(checkpoint_path):
            print(f"[WARNING] Checkpoint not found: {checkpoint_path}")
            return

        print(f"[INFO] Loading checkpoint from {checkpoint_path}")
        info = load_pretrained_weights(
            self.ac_network,
            checkpoint_path,
            load_encoder_only=load_encoder_only
        )
        print(f"[INFO] Loaded checkpoint from epoch {info['epoch']}")
        print(f"[INFO] Matched layers: {info['matched_keys']}/{info['total_keys']}")

    def forward(self, x: torch.Tensor):
        """
        前向传播

        Args:
            x: (batch, channels, 256, 256) 输入图像

        Returns:
            probs: (batch, act_num) 动作概率分布（已softmax）
            value: (batch, 1) 状态价值
        """
        # 验证输入形状
        for k, shape in enumerate(self.input_shape):
            if x.shape[k+1] != shape:
                raise ValueError(f"Input shape should be {self.input_shape}, got {x.shape[1:]}")

        # 通过 AC 网络
        probs, value = self.ac_network(x)

        return probs, value


    def freeze_encoder(self):
        """冻结编码器参数，只训练策略头"""
        # 冻结编码器所有参数
        for param in self.ac_network.encoder.parameters():
            param.requires_grad = False
        print(f"[INFO] Encoder frozen for {self.encoder_type}. Only policy heads will be trained.")

    def unfreeze_encoder(self):
        """解冻编码器参数"""
        for param in self.ac_network.encoder.parameters():
            param.requires_grad = True
        print(f"[INFO] Encoder unfrozen for {self.encoder_type}.")


class UNet_AC(BaseSegACNetwork):
    """基于 U-Net 编码器的 Actor-Critic 网络"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'bilinear': True},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )


class FCNLite_AC(BaseSegACNetwork):
    """基于 FCN-Lite 编码器的 Actor-Critic 网络"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='fcn_lite',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=False,  # FCN-Lite 不需要辅助层
            encoder_params={'variant': 'fcn8s', 'base_channels': 32},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )


class MobileNetV2_AC(BaseSegACNetwork):
    """基于 MobileNetV2 编码器的 Actor-Critic 网络"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='mobilenetv2',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'width_mult': 1.0, 'pretrained': False},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )


class DeepLabV3Plus_AC(BaseSegACNetwork):
    """基于 DeepLabV3+ 编码器的 Actor-Critic 网络"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='deeplabv3plus',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'backbone': 'resnet50', 'pretrained': False},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )


# ==================== _FREEZE 版本: 加载预训练权重 + 冻结编码器 ====================

class UNet_AC_Freeze(BaseSegACNetwork):
    """基于 U-Net 编码器的 Actor-Critic 网络 (冻结编码器，只训练策略)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'bilinear': True},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )
        self.freeze_encoder()


class FCNLite_AC_Freeze(BaseSegACNetwork):
    """基于 FCN-Lite 编码器的 Actor-Critic 网络 (冻结编码器，只训练策略)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='fcn_lite',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=False,
            encoder_params={'variant': 'fcn8s', 'base_channels': 32},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )
        self.freeze_encoder()


class MobileNetV2_AC_Freeze(BaseSegACNetwork):
    """基于 MobileNetV2 编码器的 Actor-Critic 网络 (冻结编码器，只训练策略)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='mobilenetv2',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'width_mult': 1.0, 'pretrained': False},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )
        self.freeze_encoder()


class DeepLabV3Plus_AC_Freeze(BaseSegACNetwork):
    """基于 DeepLabV3+ 编码器的 Actor-Critic 网络 (冻结编码器，只训练策略)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='deeplabv3plus',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'backbone': 'resnet50', 'pretrained': False},
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )
        self.freeze_encoder()


# ==================== _DRAFTER 版本: 全量微调 (不加载预训练权重) ====================

class UNet_AC_Drafter(BaseSegACNetwork):
    """基于 U-Net 编码器的 Actor-Critic 网络 (全量微调，从头训练)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        # 忽略 checkpoint_path，不加载预训练权重
        super().__init__(
            encoder_type='unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'bilinear': True},
            checkpoint_path=None,  # 强制不加载预训练权重
            load_encoder_only=True
        )
        print("[INFO] UNet_AC_Drafter: training from scratch (full fine-tuning)")


class FCNLite_AC_Drafter(BaseSegACNetwork):
    """基于 FCN-Lite 编码器的 Actor-Critic 网络 (全量微调，从头训练)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='fcn_lite',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=False,
            encoder_params={'variant': 'fcn8s', 'base_channels': 32},
            checkpoint_path=None,  # 强制不加载预训练权重
            load_encoder_only=True
        )
        print("[INFO] FCNLite_AC_Drafter: training from scratch (full fine-tuning)")


class MobileNetV2_AC_Drafter(BaseSegACNetwork):
    """基于 MobileNetV2 编码器的 Actor-Critic 网络 (全量微调，从头训练)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='mobilenetv2',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'width_mult': 1.0, 'pretrained': False},
            checkpoint_path=None,  # 强制不加载预训练权重
            load_encoder_only=True
        )
        print("[INFO] MobileNetV2_AC_Drafter: training from scratch (full fine-tuning)")


class DeepLabV3Plus_AC_Drafter(BaseSegACNetwork):
    """基于 DeepLabV3+ 编码器的 Actor-Critic 网络 (全量微调，从头训练)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='deeplabv3plus',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={'backbone': 'resnet50', 'pretrained': False},
            checkpoint_path=None,  # 强制不加载预训练权重
            load_encoder_only=True
        )
        print("[INFO] DeepLabV3Plus_AC_Drafter: training from scratch (full fine-tuning)")


class SwinUNet_AC(BaseSegACNetwork):
    """基于 Swin-UNet 编码器的 Actor-Critic 网络"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='swin_unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={
                'img_size': 256,
                'patch_size': 4,
                'embed_dim': 96,
                'depths': [2, 2, 2, 2],
                'num_heads': [3, 6, 12, 24],
                'window_size': 8,
                'mlp_ratio': 4.,
                'qkv_bias': True,
                'drop_rate': 0.,
                'attn_drop_rate': 0.,
                'drop_path_rate': 0.1
            },
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )


class SwinUNet_AC_Freeze(BaseSegACNetwork):
    """基于 Swin-UNet 编码器的 Actor-Critic 网络 (冻结编码器，只训练策略)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='swin_unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={
                'img_size': 256,
                'patch_size': 4,
                'embed_dim': 96,
                'depths': [2, 2, 2, 2],
                'num_heads': [3, 6, 12, 24],
                'window_size': 8,
                'mlp_ratio': 4.,
                'qkv_bias': True,
                'drop_rate': 0.,
                'attn_drop_rate': 0.,
                'drop_path_rate': 0.1
            },
            checkpoint_path=checkpoint_path,
            load_encoder_only=True
        )
        self.freeze_encoder()


class SwinUNet_AC_Drafter(BaseSegACNetwork):
    """基于 Swin-UNet 编码器的 Actor-Critic 网络 (全量微调，从头训练)"""
    def __init__(self, input_channels=1, act_num=5, checkpoint_path=None):
        super().__init__(
            encoder_type='swin_unet',
            input_channels=input_channels,
            act_num=act_num,
            hidden_dim=2048,
            use_aux_layer=True,
            encoder_params={
                'img_size': 256,
                'patch_size': 4,
                'embed_dim': 96,
                'depths': [2, 2, 2, 2],
                'num_heads': [3, 6, 12, 24],
                'window_size': 8,
                'mlp_ratio': 4.,
                'qkv_bias': True,
                'drop_rate': 0.,
                'attn_drop_rate': 0.,
                'drop_path_rate': 0.1
            },
            checkpoint_path=None,  # 强制不加载预训练权重
            load_encoder_only=True
        )
        print("[INFO] SwinUNet_AC_Drafter: training from scratch (full fine-tuning)")


# 保持与原命名风格一致的别名
SEG_UNET_AC = UNet_AC
SEG_FCNLITE_AC = FCNLite_AC
SEG_MOBILENETV2_AC = MobileNetV2_AC
SEG_DEEPLABV3PLUS_AC = DeepLabV3Plus_AC
SEG_SWINUNET_AC = SwinUNet_AC

# _FREEZE 版本别名
SEG_UNET_AC_FREEZE = UNet_AC_Freeze
SEG_FCNLITE_AC_FREEZE = FCNLite_AC_Freeze
SEG_MOBILENETV2_AC_FREEZE = MobileNetV2_AC_Freeze
SEG_DEEPLABV3PLUS_AC_FREEZE = DeepLabV3Plus_AC_Freeze
SEG_SWINUNET_AC_FREEZE = SwinUNet_AC_Freeze

# _DRAFTER 版本别名
SEG_UNET_AC_DRAFTER = UNet_AC_Drafter
SEG_FCNLITE_AC_DRAFTER = FCNLite_AC_Drafter
SEG_MOBILENETV2_AC_DRAFTER = MobileNetV2_AC_Drafter
SEG_DEEPLABV3PLUS_AC_DRAFTER = DeepLabV3Plus_AC_Drafter
SEG_SWINUNET_AC_DRAFTER = SwinUNet_AC_Drafter
