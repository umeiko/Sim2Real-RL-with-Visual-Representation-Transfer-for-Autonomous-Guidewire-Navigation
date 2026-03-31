# -*- coding: utf-8 -*-
"""
Actor-Critic 网络构建测试脚本

运行所有测试以验证网络构建是否成功
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn

from encoder_extractors import (
    DeepLabV3PlusEncoder,
    MobileNetV2Encoder,
    FCNLiteEncoder,
    UNetEncoder,
    AuxHiddenLayer
)
from actor_critic_head import ActorCriticHead, SimpleActorCritic
from full_network import EncoderActorCritic, A2CTrainer


def test_no_batchnorm(module, name):
    """检查模块是否没有BN层"""
    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in module.modules())
    if has_bn:
        print(f"  [FAIL] {name} contains BatchNorm layers!")
        return False
    else:
        print(f"  [PASS] {name} has no BatchNorm layers")
        return True


def test_encoder_outputs(encoder, name, input_shape=(2, 1, 256, 256)):
    """测试编码器输出"""
    try:
        x = torch.randn(*input_shape)
        print(f"  [INFO] Input shape: {x.shape}")

        if name == 'MobileNetV2':
            out, skips = encoder(x)
            print(f"  [PASS] {name} output shape: {out.shape}, skips: {len(skips)}")
        else:
            out = encoder(x)
            print(f"  [PASS] {name} output shape: {out.shape}")

        return True
    except Exception as e:
        print(f"  [FAIL] {name} forward failed: {e}")
        return False


def test_actor_critic_head(head, name, input_dim):
    """测试Actor-Critic头"""
    try:
        x = torch.randn(2, input_dim)
        print(f"  [INFO] Input shape: {x.shape}")
        probs, values = head(x)

        # 检查输出维度 - 动作概率应该是 (batch, 5)
        if probs.shape != (2, 5):
            print(f"  [FAIL] {name} action_probs shape mismatch: {probs.shape}, expected (2, 5)")
            return False

        # 状态价值应该是 (batch, 1)
        if values.shape != (2, 1):
            print(f"  [FAIL] {name} state_value shape mismatch: {values.shape}, expected (2, 1)")
            return False

        # 检查概率和为1 (softmax验证)
        prob_sums = probs.sum(dim=-1)
        if not torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6):
            print(f"  [FAIL] {name} action_probs don't sum to 1: {prob_sums}")
            return False

        # 检查概率在有效范围内
        if not (probs >= 0).all():
            print(f"  [FAIL] {name} action_probs contain negative values")
            return False

        if not (probs <= 1).all():
            print(f"  [FAIL] {name} action_probs contain values > 1")
            return False

        print(f"  [PASS] {name} output correct (probs: {probs.shape}, values: {values.shape})")
        return True

    except Exception as e:
        print(f"  [FAIL] {name} forward failed: {e}")
        return False


def test_full_network(model, name):
    """测试完整网络"""
    try:
        x = torch.randn(2, 1, 256, 256)
        print(f"  [INFO] Input shape: {x.shape}")

        # 前向传播
        probs, values = model(x)

        # 验证输出形状
        if probs.shape != (2, 5):
            print(f"  [FAIL] {name} action_probs shape mismatch: {probs.shape}, expected (2, 5)")
            return False

        if values.shape != (2, 1):
            print(f"  [FAIL] {name} state_value shape mismatch: {values.shape}, expected (2, 1)")
            return False

        # 验证动作概率是softmax输出（和为1）
        prob_sums = probs.sum(dim=-1)
        if not torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6):
            print(f"  [FAIL] {name} action_probs don't sum to 1: {prob_sums}")
            return False

        # 验证动作概率在0-1之间
        if not (probs >= 0).all() and (probs <= 1).all():
            print(f"  [FAIL] {name} action_probs not in [0, 1] range")
            return False

        # 动作选择
        action, prob, value = model.select_action(x[0])

        # 验证动作索引在有效范围内
        if not 0 <= action < 5:
            print(f"  [FAIL] {name} action {action} out of range [0, 4]")
            return False

        # 评估
        actions = torch.randint(0, 5, (2,))
        log_probs, vals, entropy = model.evaluate(x, actions)

        print(f"  [PASS] {name} all functions work (probs: {probs.shape}, values: {values.shape})")
        return True

    except Exception as e:
        print(f"  [FAIL] {name} test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gradient_flow(model, name):
    """测试梯度传播"""
    try:
        model.train()  # 确保在训练模式
        model.zero_grad()  # 清零梯度

        x = torch.randn(2, 1, 256, 256)
        actions = torch.randint(0, 5, (2,))

        # 前向传播
        log_probs, values, entropy = model.evaluate(x, actions)

        # 计算损失并反向传播
        loss = -(log_probs.mean() + 0.01 * entropy.mean())
        loss.backward()

        # 统计有梯度的参数元素数量
        grad_elements = sum(p.grad.numel() for p in model.parameters()
                           if p.requires_grad and p.grad is not None)
        total_elements = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # 统计有梯度的参数张量数量（用于参考）
        grad_tensors = sum(1 for p in model.parameters()
                          if p.requires_grad and p.grad is not None)

        if grad_elements > 0:
            grad_ratio = grad_elements / total_elements * 100 if total_elements > 0 else 0
            print(f"  [PASS] {name} gradients flow correctly ({grad_elements:,}/{total_elements:,} elements, {grad_ratio:.1f}%)")
            return True
        else:
            print(f"  [FAIL] {name} no gradients detected")
            return False

    except Exception as e:
        print(f"  [FAIL] {name} gradient test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("=" * 70)
    print("Actor-Critic Network Build Test")
    print("=" * 70)

    all_passed = True

    # ========================================
    # Test 1: Encoder Extractors
    # ========================================
    print("\n[Test 1] Encoder Extractors (No BN)")
    print("-" * 70)

    encoders = [
        ('DeepLabV3+', DeepLabV3PlusEncoder(backbone='resnet50', pretrained=False)),
        ('MobileNetV2', MobileNetV2Encoder(width_mult=1.0, pretrained=False)),
        ('FCN-Lite', FCNLiteEncoder(variant='fcn8s', base_channels=32)),
        ('U-Net', UNetEncoder(bilinear=True)),
    ]

    for name, encoder in encoders:
        print(f"\n{name}:")
        all_passed &= test_no_batchnorm(encoder, name)
        # U-Net输出tuple，特殊处理
        if name == 'U-Net':
            try:
                x = torch.randn(2, 1, 256, 256)
                print(f"  [INFO] Input shape: {x.shape}")
                out, skips = encoder(x)
                # 验证输出形状 - U-Net下采样4次 256/16=16
                expected_shape = (2, 512, 16, 16)  # bilinear=True时输出512通道, 16x16空间尺寸
                if out.shape != expected_shape:
                    print(f"  [FAIL] {name} output shape {out.shape} != {expected_shape}")
                    all_passed = False
                elif len(skips) != 4:
                    print(f"  [FAIL] {name} expected 4 skips, got {len(skips)}")
                    all_passed = False
                else:
                    print(f"  [PASS] {name} output shape: {out.shape}, skips: {len(skips)}")
            except Exception as e:
                print(f"  [FAIL] {name} forward failed: {e}")
                all_passed = False
        else:
            all_passed &= test_encoder_outputs(encoder, name)

    # ========================================
    # Test 2: Aux-Hidden Layer
    # ========================================
    print("\n[Test 2] Aux-Hidden Layer")
    print("-" * 70)

    aux_layer = AuxHiddenLayer(in_channels=512, hidden_dim=2048)
    x = torch.randn(2, 512, 8, 8)
    out = aux_layer(x)

    if out.shape == (2, 2048):
        print(f"  [PASS] Aux-Hidden Layer output shape correct: {out.shape}")
    else:
        print(f"  [FAIL] Aux-Hidden Layer output shape wrong: {out.shape}")
        all_passed = False

    all_passed &= test_no_batchnorm(aux_layer, "Aux-Hidden Layer")

    # ========================================
    # Test 3: Actor-Critic Heads
    # ========================================
    print("\n[Test 3] Actor-Critic Heads")
    print("-" * 70)

    # Standard head
    ac_head = ActorCriticHead(hidden_dim=2048, action_dim=5)
    print("\nStandard Actor-Critic Head:")
    all_passed &= test_no_batchnorm(ac_head, "AC Head")
    all_passed &= test_actor_critic_head(ac_head, "AC Head", 2048)

    # Simple head
    simple_ac = SimpleActorCritic(feature_dim=512, action_dim=5)
    print("\nSimple Actor-Critic (for FCN-Lite):")
    all_passed &= test_no_batchnorm(simple_ac, "Simple AC")

    # 测试4D输入
    x_4d = torch.randn(2, 512, 8, 8)
    probs, vals = simple_ac(x_4d)

    # 验证形状
    if probs.shape != (2, 5):
        print(f"  [FAIL] Simple AC 4D input probs shape {probs.shape} != (2, 5)")
        all_passed = False
    elif vals.shape != (2, 1):
        print(f"  [FAIL] Simple AC 4D input values shape {vals.shape} != (2, 1)")
        all_passed = False
    else:
        # 验证概率和为1
        prob_sums = probs.sum(dim=-1)
        if not torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6):
            print(f"  [FAIL] Simple AC 4D input probs sum != 1: {prob_sums}")
            all_passed = False
        else:
            print(f"  [PASS] Simple AC handles 4D input (probs: {probs.shape}, values: {vals.shape})")

    # ========================================
    # Test 4: Full Networks
    # ========================================
    print("\n[Test 4] Full Networks")
    print("-" * 70)

    full_configs = [
        ('DeepLabV3+ AC', 'deeplabv3plus', {'backbone': 'resnet50', 'pretrained': False}, True),
        ('MobileNetV2 AC', 'mobilenetv2', {'width_mult': 1.0, 'pretrained': False}, True),
        ('FCN-Lite AC', 'fcn_lite', {'variant': 'fcn8s', 'base_channels': 32}, False),
        ('U-Net AC', 'unet', {'bilinear': True}, True),
    ]

    for name, encoder_type, params, use_aux in full_configs:
        print(f"\n{name}:")

        model = EncoderActorCritic(
            encoder_type=encoder_type,
            action_dim=5,
            hidden_dim=2048,
            encoder_params=params,
            use_aux_layer=use_aux
        )

        all_passed &= test_no_batchnorm(model, name)
        all_passed &= test_full_network(model, name)
        all_passed &= test_gradient_flow(model, name)

        # 测试参数量
        total = sum(p.numel() for p in model.parameters())
        print(f"  [INFO] Total parameters: {total:,}")

    # ========================================
    # Test 5: A2C Trainer
    # ========================================
    print("\n[Test 5] A2C Trainer")
    print("-" * 70)

    model = EncoderActorCritic(
        encoder_type='fcn_lite',
        action_dim=5,
        encoder_params={'base_channels': 32}
    )

    trainer = A2CTrainer(model, lr=3e-4)

    # 模拟训练数据
    states = torch.randn(4, 1, 256, 256)
    actions = torch.randint(0, 5, (4,))
    rewards = torch.randn(4)
    dones = torch.zeros(4)
    next_states = torch.randn(4, 1, 256, 256)

    metrics = trainer.update(states, actions, rewards, dones, next_states)

    if all(k in metrics for k in ['total_loss', 'actor_loss', 'critic_loss', 'entropy']):
        print("  [PASS] A2C Trainer update successful")
        print(f"  [INFO] Loss: {metrics['total_loss']:.4f}")
    else:
        print("  [FAIL] A2C Trainer update failed")
        all_passed = False

    # ========================================
    # Summary
    # ========================================
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL TESTS PASSED!")
        print("Actor-Critic network build successful.")
    else:
        print("SOME TESTS FAILED!")
        print("Please check the errors above.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
