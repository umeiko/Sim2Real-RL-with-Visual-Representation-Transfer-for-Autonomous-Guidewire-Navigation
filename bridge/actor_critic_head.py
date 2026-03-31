# -*- coding: utf-8 -*-
"""
Actor-Critic 决策网络头部（无BN版本）

标准的Actor-Critic架构，用于强化学习任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCriticHead(nn.Module):
    """
    Actor-Critic 双头网络

    结构:
    - Shared Layer: 共享特征提取
    - Actor: 策略网络，输出动作概率分布
    - Critic: 价值网络，输出状态价值
    """

    def __init__(self, hidden_dim: int = 2048, action_dim: int = 5):
        """
        Args:
            hidden_dim: 输入隐藏维度（辅助层输出维度）
            action_dim: 动作空间维度（输出动作数）
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.action_dim = action_dim

        # 共享层 (Shared Layer)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True)
        )

        # Actor分支: 策略网络
        # FC 2048 -> FC 1024 -> ReLU -> FC 5 -> SoftMax
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, action_dim)
            # 注意：不在此处使用SoftMax，而是在forward中应用
        )

        # Critic分支: 价值网络
        # FC 2048 -> FC 1024 -> ReLU -> FC 1
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1)
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """使用He初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.out_features == 1:  # Critic 最后一层使用温和初始化
                    nn.init.uniform_(m.weight, -0.01, 0.01)
                    nn.init.constant_(m.bias, 0)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m.out_features != 1:
                    nn.init.constant_(m.bias, 0)

    def forward(self, hidden: torch.Tensor) -> tuple:
        """
        前向传播

        Args:
            hidden: (B, hidden_dim) 隐藏层特征

        Returns:
            action_probs: (B, action_dim) 动作概率分布
            state_value: (B, 1) 状态价值估计
        """
        # 共享特征
        shared_feat = self.shared(hidden)

        # Actor输出 (SoftMax确保概率和为1)
        action_logits = self.actor(shared_feat)
        action_probs = F.softmax(action_logits, dim=-1)

        # Critic输出
        state_value = self.critic(shared_feat)

        return action_probs, state_value

    def evaluate_actions(self, hidden: torch.Tensor, actions: torch.Tensor) -> tuple:
        """
        评估动作（用于训练）

        Args:
            hidden: (B, hidden_dim) 状态特征
            actions: (B,) 执行的动作索引

        Returns:
            log_probs: (B,) 动作对数概率
            state_value: (B, 1) 状态价值
            entropy: (B,) 策略熵
        """
        action_probs, state_value = self.forward(hidden)

        # 创建动作分布
        dist = torch.distributions.Categorical(action_probs)

        # 计算对数概率
        log_probs = dist.log_prob(actions)

        # 计算熵
        entropy = dist.entropy()

        return log_probs, state_value, entropy

    def select_action(self, hidden: torch.Tensor, deterministic: bool = False) -> tuple:
        """
        选择动作（用于推理）

        Args:
            hidden: (B, hidden_dim) 或 (hidden_dim,) 状态特征
            deterministic: 是否确定性选择（取概率最大）

        Returns:
            action: 选中的动作索引
            action_prob: 动作概率
        """
        if hidden.dim() == 1:
            hidden = hidden.unsqueeze(0)

        action_probs, state_value = self.forward(hidden)

        if deterministic:
            # 确定性选择：取概率最大的动作
            action = torch.argmax(action_probs, dim=-1)
        else:
            # 随机采样
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()

        action_prob = action_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)

        return action.item(), action_prob.item(), state_value.item()


class SimpleActorCritic(nn.Module):
    """
    简化版Actor-Critic（单隐藏层版本）

    适用于轻量级编码器（如FCN-Lite）
    """

    def __init__(self, feature_dim: int, action_dim: int = 5):
        """
        Args:
            feature_dim: 编码器输出特征维度（无需辅助层）
            action_dim: 动作空间维度
        """
        super().__init__()

        # 直接处理编码器输出特征
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, 1024),
            nn.ReLU(inplace=True)
        )

        # Actor
        self.actor = nn.Linear(1024, action_dim)

        # Critic
        self.critic = nn.Linear(1024, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m.out_features == 1:  # Critic 最后一层使用温和初始化
                    nn.init.uniform_(m.weight, -0.01, 0.01)
                    nn.init.constant_(m.bias, 0)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m.out_features != 1:
                    nn.init.constant_(m.bias, 0)

    def forward(self, features: torch.Tensor) -> tuple:
        """
        Args:
            features: (B, feature_dim) 编码器输出（已展平）

        Returns:
            action_probs: (B, action_dim)
            state_value: (B, 1)
        """
        # 如果输入是4D特征图，先进行全局平均池化
        if features.dim() == 4:
            features = F.adaptive_avg_pool2d(features, (1, 1))
            features = features.view(features.size(0), -1)

        shared_feat = self.shared(features)

        action_probs = F.softmax(self.actor(shared_feat), dim=-1)
        state_value = self.critic(shared_feat)

        return action_probs, state_value


if __name__ == '__main__':
    """测试Actor-Critic网络"""
    print("=" * 60)
    print("Testing Actor-Critic Heads (No BN)")
    print("=" * 60)

    batch_size = 4
    hidden_dim = 2048
    action_dim = 5

    # 测试标准版
    print("\n1. Standard Actor-Critic Head:")
    ac_head = ActorCriticHead(hidden_dim=hidden_dim, action_dim=action_dim)

    hidden = torch.randn(batch_size, hidden_dim)
    action_probs, state_value = ac_head(hidden)

    print(f"   Input shape: {hidden.shape}")
    print(f"   Action probs shape: {action_probs.shape}")
    print(f"   State value shape: {state_value.shape}")
    print(f"   Action probs sum: {action_probs.sum(dim=-1)}")
    print(f"   Has BN: {any(isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d) for m in ac_head.modules())}")

    # 测试动作选择
    print("\n2. Action Selection:")
    action, prob, value = ac_head.select_action(hidden[0], deterministic=False)
    print(f"   Selected action: {action}, Prob: {prob:.4f}, Value: {value:.4f}")

    # 测试动作评估
    print("\n3. Action Evaluation:")
    actions = torch.randint(0, action_dim, (batch_size,))
    log_probs, values, entropy = ac_head.evaluate_actions(hidden, actions)
    print(f"   Log probs shape: {log_probs.shape}")
    print(f"   Entropy: {entropy.mean().item():.4f}")

    # 测试简化版
    print("\n4. Simple Actor-Critic (for FCN-Lite):")
    simple_ac = SimpleActorCritic(feature_dim=512, action_dim=action_dim)

    # 测试4D输入
    features_4d = torch.randn(batch_size, 512, 8, 8)
    probs, vals = simple_ac(features_4d)
    print(f"   Input (4D) shape: {features_4d.shape}")
    print(f"   Output probs shape: {probs.shape}")

    # 测试2D输入
    features_2d = torch.randn(batch_size, 512)
    probs, vals = simple_ac(features_2d)
    print(f"   Input (2D) shape: {features_2d.shape}")
    print(f"   Output probs shape: {probs.shape}")

    print("\n" + "=" * 60)
    print("All Actor-Critic tests passed!")
    print("=" * 60)
