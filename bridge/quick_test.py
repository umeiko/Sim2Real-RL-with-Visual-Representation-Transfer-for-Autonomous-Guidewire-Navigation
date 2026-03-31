# -*- coding: utf-8 -*-
"""
快速测试脚本 - 验证256x256单通道输入

用法:
    python quick_test.py [模型类型]

模型类型可选: deeplabv3plus | mobilenetv2 | fcn_lite | all
默认: all
"""

import sys
import torch
import torch.nn as nn
from full_network import EncoderActorCritic


def test_model(encoder_type, action_dim=5):
    """测试单个模型"""
    print(f"\n{'='*60}")
    print(f"Testing: {encoder_type.upper()}")
    print('='*60)

    try:
        # 创建模型
        print(f"\n[1] Creating model...")

        if encoder_type == 'deeplabv3plus':
            model = EncoderActorCritic(
                encoder_type='deeplabv3plus',
                action_dim=action_dim,
                hidden_dim=2048,
                encoder_params={'backbone': 'resnet50', 'pretrained': False},
                use_aux_layer=True
            )
        elif encoder_type == 'mobilenetv2':
            model = EncoderActorCritic(
                encoder_type='mobilenetv2',
                action_dim=action_dim,
                hidden_dim=2048,
                encoder_params={'width_mult': 1.0, 'pretrained': False},
                use_aux_layer=True
            )
        elif encoder_type == 'fcn_lite':
            model = EncoderActorCritic(
                encoder_type='fcn_lite',
                action_dim=action_dim,
                encoder_params={'variant': 'fcn8s', 'base_channels': 32},
                use_aux_layer=False
            )
        else:
            print(f"[ERROR] Unknown model type: {encoder_type}")
            return False

        # 统计参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")

        # 创建256x256单通道输入
        print(f"\n[2] Testing 256x256 single channel input...")

        # 测试批次输入
        batch_size = 4
        x = torch.randn(batch_size, 1, 256, 256)
        print(f"  Input shape: {x.shape}")
        print(f"  Input dtype: {x.dtype}")
        print(f"  Input range: [{x.min():.3f}, {x.max():.3f}]")

        # 前向传播
        model.eval()
        with torch.no_grad():
            action_probs, state_value = model(x)

        print(f"\n[3] Output verification:")
        print(f"  Action probs shape: {action_probs.shape}")
        print(f"  State value shape: {state_value.shape}")

        # 验证动作概率
        prob_sums = action_probs.sum(dim=-1)
        print(f"\n[4] Action probability check:")
        print(f"  Probabilities sum: {prob_sums.tolist()}")
        print(f"  All close to 1.0: {torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-6)}")
        print(f"  Sample probs (first batch): {action_probs[0].tolist()}")

        # 验证状态价值
        print(f"\n[5] State value check:")
        print(f"  Values: {state_value.squeeze().tolist()}")
        print(f"  Value range: [{state_value.min():.3f}, {state_value.max():.3f}]")

        # 测试单样本输入
        print(f"\n[6] Testing single sample (256x256)...")
        x_single = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            probs_single, value_single = model(x_single)
        print(f"  Single input shape: {x_single.shape}")
        print(f"  Output probs shape: {probs_single.shape}")
        print(f"  Output value shape: {value_single.shape}")

        # 测试动作选择
        print(f"\n[7] Testing action selection...")
        action, prob, value = model.select_action(x[0], deterministic=False)
        print(f"  Selected action: {action}")
        print(f"  Action probability: {prob:.4f}")
        print(f"  State value: {value:.4f}")

        # 测试确定性选择
        action_det, _, _ = model.select_action(x[0], deterministic=True)
        print(f"  Deterministic action: {action_det}")

        print(f"\n[PASS] {encoder_type.upper()} test PASSED!")
        return True

    except Exception as e:
        print(f"\n[FAIL] {encoder_type.upper()} test FAILED!")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    # 获取命令行参数
    model_type = sys.argv[1] if len(sys.argv) > 1 else 'all'

    print("="*60)
    print("Actor-Critic Network Quick Test")
    print("Input: 256x256 single channel grayscale")
    print("="*60)

    models_to_test = []

    if model_type == 'all':
        models_to_test = ['deeplabv3plus', 'mobilenetv2', 'fcn_lite']
    elif model_type in ['deeplabv3plus', 'mobilenetv2', 'fcn_lite']:
        models_to_test = [model_type]
    else:
        print(f"\n[ERROR] Unknown model type: {model_type}")
        print("Usage: python quick_test.py [deeplabv3plus|mobilenetv2|fcn_lite|all]")
        sys.exit(1)

    # 运行测试
    results = {}
    for model_name in models_to_test:
        results[model_name] = test_model(model_name)

    # 汇总结果
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    for model_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {model_name:20s}: {status}")

    all_passed = all(results.values())

    print("="*60)
    if all_passed:
        print("All tests PASSED!")
        return 0
    else:
        print("Some tests FAILED!")
        return 1


if __name__ == '__main__':
    exit(main())
