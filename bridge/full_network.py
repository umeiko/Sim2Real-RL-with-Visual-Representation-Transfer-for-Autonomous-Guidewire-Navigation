# -*- coding: utf-8 -*-
"""
完整的 Actor-Critic 决策网络

整合编码器提取、辅助层（可选）和决策头部
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import logging

from encoder_extractors import (
    DeepLabV3PlusEncoder,
    MobileNetV2Encoder,
    FCNLiteEncoder,
    UNetEncoder,
    SwinUNetEncoder,
    AuxHiddenLayer
)
from actor_critic_head import ActorCriticHead, SimpleActorCritic
logger = logging.getLogger(__name__)

class EncoderActorCritic(nn.Module):
    """
    完整的编码器 + Actor-Critic 决策网络

    架构:
    1. 编码器（DeepLabV3+/MobileNetV2/FCN-Lite）
    2. 辅助隐藏层（可选，MobileNetV2需要，FCN-Lite不需要）
    3. Actor-Critic决策头
    """

    def __init__(
        self,
        encoder_type: str,
        action_dim: int = 5,
        hidden_dim: int = 2048,
        encoder_params: Optional[dict] = None,
        use_aux_layer: bool = True
    ):
        """
        Args:
            encoder_type: 'deeplabv3plus', 'mobilenetv2', 'fcn_lite'
            action_dim: 动作空间维度
            hidden_dim: Actor-Critic输入维度
            encoder_params: 编码器特定参数
            use_aux_layer: 是否使用辅助隐藏层
        """
        super().__init__()

        self.encoder_type = encoder_type
        self.action_dim = action_dim
        self.use_aux_layer = use_aux_layer

        encoder_params = encoder_params or {}

        # 创建编码器
        if encoder_type == 'deeplabv3plus':
            self.encoder = DeepLabV3PlusEncoder(
                backbone=encoder_params.get('backbone', 'resnet50'),
                pretrained=encoder_params.get('pretrained', False)
            )
            # DeepLabV3+输出304通道（256+48）
            self.aux_layer = AuxHiddenLayer(304, hidden_dim) if use_aux_layer else None
            self.ac_head = ActorCriticHead(hidden_dim, action_dim)

        elif encoder_type == 'mobilenetv2':
            self.encoder = MobileNetV2Encoder(
                width_mult=encoder_params.get('width_mult', 1.0),
                pretrained=encoder_params.get('pretrained', False)
            )
            # MobileNetV2输出1280通道（stage5）
            self.aux_layer = AuxHiddenLayer(1280, hidden_dim) if use_aux_layer else None
            self.ac_head = ActorCriticHead(hidden_dim, action_dim)

        elif encoder_type == 'fcn_lite':
            self.encoder = FCNLiteEncoder(
                variant=encoder_params.get('variant', 'fcn8s'),
                base_channels=encoder_params.get('base_channels', 32)
            )
            # FCN-Lite不需要辅助层，直接使用fc7特征
            self.aux_layer = None
            # 使用简化版Actor-Critic
            fc7_channels = encoder_params.get('base_channels', 32) * 16
            self.ac_head = SimpleActorCritic(fc7_channels, action_dim)

        elif encoder_type == 'unet':
            self.encoder = UNetEncoder(
                bilinear=encoder_params.get('bilinear', True)
            )
            # U-Net输出512或1024通道（取决于bilinear设置）
            encoder_out = 512 if encoder_params.get('bilinear', True) else 1024
            self.aux_layer = AuxHiddenLayer(encoder_out, hidden_dim) if use_aux_layer else None
            self.ac_head = ActorCriticHead(hidden_dim, action_dim)

        elif encoder_type in ['swin_unet', 'swin']:
            self.encoder = SwinUNetEncoder(
                img_size=encoder_params.get('img_size', 256),
                patch_size=encoder_params.get('patch_size', 4),
                in_channels=1,  # 固定为1通道（与其他编码器一致）
                num_classes=encoder_params.get('num_classes', 2),
                embed_dim=encoder_params.get('embed_dim', 96),
                depths=encoder_params.get('depths', [2, 2, 2, 2]),
                num_heads=encoder_params.get('num_heads', [3, 6, 12, 24]),
                window_size=encoder_params.get('window_size', 8),
                mlp_ratio=encoder_params.get('mlp_ratio', 4.),
                qkv_bias=encoder_params.get('qkv_bias', True),
                drop_rate=encoder_params.get('drop_rate', 0.),
                attn_drop_rate=encoder_params.get('attn_drop_rate', 0.),
                drop_path_rate=encoder_params.get('drop_path_rate', 0.1)
            )
            # Swin-UNet输出通道数（embed_dim * 2^(depths-1)）
            self.aux_layer = AuxHiddenLayer(self.encoder.out_channels, hidden_dim) if use_aux_layer else None
            self.ac_head = ActorCriticHead(hidden_dim, action_dim)

        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # 冻结编码器（可选）
        self.encoder_frozen = False

    def freeze_encoder(self):
        """冻结编码器参数"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder_frozen = True

    def unfreeze_encoder(self):
        """解冻编码器参数"""
        for param in self.encoder.parameters():
            param.requires_grad = True
        self.encoder_frozen = False

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            state: (B, C, H, W) 输入图像

        Returns:
            action_probs: (B, action_dim) 动作概率分布
            state_value: (B, 1) 状态价值估计
        """
        # 编码器提取特征
        features = self.encoder(state)

        # 处理有多输出的编码器（MobileNetV2、U-Net和Swin-UNet）
        if self.encoder_type in ['mobilenetv2', 'unet', 'swin_unet', 'swin'] and isinstance(features, tuple):
            features = features[0]  # 取主要特征，跳过跳跃连接

        # 辅助层（如果需要）
        if self.aux_layer is not None:
            hidden = self.aux_layer(features)
            action_probs, state_value = self.ac_head(hidden)
        else:
            # FCN-Lite直接传递特征到决策头
            action_probs, state_value = self.ac_head(features)

        return action_probs, state_value

    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        选择动作（推理模式）

        Args:
            state: (C, H, W) 或 (B, C, H, W) 输入图像
            deterministic: 是否确定性选择

        Returns:
            action: 选中的动作索引
            action_prob: 动作概率
            state_value: 状态价值
        """
        if state.dim() == 3:
            state = state.unsqueeze(0)

        self.eval()
        with torch.no_grad():
            action_probs, state_value = self.forward(state)

            if deterministic:
                action = torch.argmax(action_probs, dim=-1)
            else:
                dist = torch.distributions.Categorical(action_probs)
                action = dist.sample()

            action_idx = action.item()
            action_prob = action_probs[0, action_idx].item()
            value = state_value[0, 0].item()

        return action_idx, action_prob, value

    def evaluate(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估状态-动作对（训练模式）

        Args:
            state: (B, C, H, W) 输入图像
            action: (B,) 动作索引

        Returns:
            log_probs: (B,) 动作对数概率
            state_value: (B, 1) 状态价值
            entropy: (B,) 策略熵
        """
        action_probs, state_value = self.forward(state)

        dist = torch.distributions.Categorical(action_probs)
        log_probs = dist.log_prob(action)
        entropy = dist.entropy()

        return log_probs.unsqueeze(-1), state_value, entropy.unsqueeze(-1)


class A2CTrainer:
    """
    A2C (Advantage Actor-Critic) 训练器
    """

    def __init__(
        self,
        model: EncoderActorCritic,
        lr: float = 3e-4,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5
    ):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

    def compute_returns(self, rewards: torch.Tensor, dones: torch.Tensor, next_values: torch.Tensor) -> torch.Tensor:
        """计算折扣回报"""
        returns = torch.zeros_like(rewards)
        running_return = 0

        for t in reversed(range(len(rewards))):
            running_return = rewards[t] + self.gamma * running_return * (1 - dones[t])
            returns[t] = running_return

        return returns

    def update(self, states, actions, rewards, dones, next_states):
        """
        更新模型参数

        Args:
            states: (B, C, H, W)
            actions: (B,)
            rewards: (B,)
            dones: (B,)
            next_states: (B, C, H, W)
        """
        # 前向传播
        log_probs, state_values, entropy = self.model.evaluate(states, actions)

        with torch.no_grad():
            _, next_values = self.model(next_states)

        # 计算回报
        returns = self.compute_returns(rewards, dones, next_values.squeeze(-1))

        # 计算优势
        advantages = returns - state_values.squeeze(-1)

        # Actor损失（策略梯度）
        actor_loss = -(log_probs.squeeze(-1) * advantages.detach()).mean()

        # Critic损失（MSE）
        critic_loss = F.mse_loss(state_values.squeeze(-1), returns)

        # 熵奖励（鼓励探索）
        entropy_loss = -entropy.mean()

        # 总损失
        total_loss = actor_loss + self.value_coef * critic_loss + self.entropy_coef * entropy_loss

        # 反向传播
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item(),
            'entropy': entropy.mean().item(),
            'mean_value': state_values.mean().item()
        }


if __name__ == '__main__':
    """测试完整网络"""
    print("=" * 60)
    print("Testing Full Encoder-ActorCritic Networks")
    print("=" * 60)

    batch_size = 2
    action_dim = 5

    # 测试配置
    configs = [
        ('deeplabv3plus', {'backbone': 'resnet50', 'pretrained': False}, True),
        ('mobilenetv2', {'width_mult': 1.0, 'pretrained': False}, True),
        ('fcn_lite', {'variant': 'fcn8s', 'base_channels': 32}, False),
    ]

    for encoder_type, encoder_params, use_aux in configs:
        print(f"\n{encoder_type.upper()}:")
        print("-" * 40)

        model = EncoderActorCritic(
            encoder_type=encoder_type,
            action_dim=action_dim,
            hidden_dim=2048,
            encoder_params=encoder_params,
            use_aux_layer=use_aux
        )

        # 统计参数量
        encoder_params = sum(p.numel() for p in model.encoder.parameters())
        head_params = sum(p.numel() for p in model.ac_head.parameters())
        total_params = sum(p.numel() for p in model.parameters())

        print(f"  Encoder params: {encoder_params:,}")
        print(f"  AC Head params: {head_params:,}")
        print(f"  Total params: {total_params:,}")

        # 前向传播测试
        x = torch.randn(batch_size, 1, 256, 256)
        action_probs, state_value = model(x)

        print(f"  Input shape: {x.shape}")
        print(f"  Action probs shape: {action_probs.shape}")
        print(f"  State value shape: {state_value.shape}")
        print(f"  Action probs sum: {action_probs.sum(dim=-1).tolist()}")

        # 动作选择测试
        action, prob, value = model.select_action(x[0], deterministic=False)
        print(f"  Sample action: {action}, prob: {prob:.4f}, value: {value:.4f}")

        # 检查BN层
        has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules())
        print(f"  Has BN: {has_bn}")

        # 冻结/解冻测试
        model.freeze_encoder()
        print(f"  Encoder frozen: {model.encoder_frozen}")
        model.unfreeze_encoder()
        print(f"  Encoder frozen: {model.encoder_frozen}")

    print("\n" + "=" * 60)
    print("All full network tests passed!")
    print("=" * 60)
