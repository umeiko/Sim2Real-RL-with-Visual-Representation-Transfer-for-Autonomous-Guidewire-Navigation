# -*- coding: utf-8 -*-
"""
Checkpoint 加载功能完整测试

验证从 checkpoints 文件夹自动匹配并加载权重的功能
"""

import torch
from full_network import EncoderActorCritic
from checkpoint_loader import (
    find_checkpoint,
    load_pretrained_weights,
    load_model_with_checkpoint
)


def test_find_all_checkpoints():
    """测试查找所有模型的 checkpoint"""
    print("=" * 70)
    print("Test 1: Find All Checkpoints")
    print("=" * 70)

    models = ['unet', 'fcn_lite', 'mobilenetv2', 'deeplabv3plus']

    results = {}
    for model_name in models:
        print(f"\nSearching: {model_name}")
        checkpoint_path = find_checkpoint(model_name)
        if checkpoint_path:
            print(f"  [OK] Found: {checkpoint_path}")
            results[model_name] = checkpoint_path
        else:
            print(f"  [MISSING] Not found")
            results[model_name] = None

    return results


def test_load_weights(model_name, checkpoint_path):
    """测试加载权重到模型"""
    print(f"\n{'='*70}")
    print(f"Test 2: Load {model_name.upper()} Weights")
    print("=" * 70)

    # 创建模型
    if model_name == 'unet':
        model = EncoderActorCritic('unet', action_dim=5, encoder_params={'bilinear': True}, use_aux_layer=True)
    elif model_name == 'fcn_lite':
        model = EncoderActorCritic('fcn_lite', action_dim=5, encoder_params={'base_channels': 32}, use_aux_layer=False)
    elif model_name == 'mobilenetv2':
        model = EncoderActorCritic('mobilenetv2', action_dim=5, use_aux_layer=True)
    elif model_name == 'deeplabv3plus':
        model = EncoderActorCritic('deeplabv3plus', action_dim=5, encoder_params={'backbone': 'resnet50'}, use_aux_layer=True)
    else:
        print(f"Unknown model: {model_name}")
        return False

    # 记录加载前的参数（用于验证）
    sample_key = list(model.state_dict().keys())[0]
    weight_before = model.state_dict()[sample_key].clone()

    # 加载权重
    info = load_pretrained_weights(model, checkpoint_path, load_encoder_only=True)

    # 验证权重是否已加载
    weight_after = model.state_dict()[sample_key].clone()
    weights_changed = not torch.allclose(weight_before, weight_after)

    print(f"\nLoad Summary:")
    print(f"  Model: {model_name}")
    print(f"  Checkpoint: {info['checkpoint_path']}")
    print(f"  Epoch: {info['epoch']}")
    print(f"  Val IoU: {info.get('val_iou', 'N/A')}")
    print(f"  Matched layers: {info['matched_keys']}/{info['total_keys']}")
    print(f"  Weights changed: {weights_changed}")

    # 测试前向传播
    print(f"\nForward Pass Test:")
    x = torch.randn(1, 1, 256, 256)
    model.eval()
    with torch.no_grad():
        action_probs, state_value = model(x)

    print(f"  Input shape: {x.shape}")
    print(f"  Output probs shape: {action_probs.shape}")
    print(f"  Output value shape: {state_value.shape}")
    print(f"  Probs sum: {action_probs.sum().item():.4f}")
    print(f"  Value: {state_value.item():.4f}")

    return info['matched_keys'] > 0


def test_auto_load():
    """测试自动加载功能"""
    print(f"\n{'='*70}")
    print("Test 3: Auto Load Function")
    print("=" * 70)

    model_name = 'unet'
    print(f"\nAuto loading {model_name}...")

    model = EncoderActorCritic('unet', action_dim=5, use_aux_layer=True)
    model, info = load_model_with_checkpoint(model, model_name, load_encoder_only=True)

    if info['checkpoint_path']:
        print(f"[OK] Successfully auto-loaded checkpoint")
        print(f"  Path: {info['checkpoint_path']}")
        print(f"  Loaded layers: {info['matched_keys']}/{info['total_keys']}")
        return True
    else:
        print(f"[FAIL] Failed to auto-load checkpoint")
        return False


def compare_random_vs_pretrained():
    """对比随机初始化 vs 预训练权重的效果"""
    print(f"\n{'='*70}")
    print("Test 4: Random vs Pretrained Comparison")
    print("=" * 70)

    checkpoint_path = find_checkpoint('unet')
    if not checkpoint_path:
        print("No checkpoint found, skipping comparison")
        return

    # 创建两个模型
    model_random = EncoderActorCritic('unet', action_dim=5, use_aux_layer=True)
    model_pretrained = EncoderActorCritic('unet', action_dim=5, use_aux_layer=True)

    # 加载权重到第二个模型
    load_pretrained_weights(model_pretrained, checkpoint_path, load_encoder_only=True)

    # 测试输入
    x = torch.randn(1, 1, 256, 256)

    model_random.eval()
    model_pretrained.eval()

    with torch.no_grad():
        probs_random, value_random = model_random(x)
        probs_pretrained, value_pretrained = model_pretrained(x)

    print(f"\nRandom Model:")
    print(f"  Action probs: {probs_random[0].tolist()}")
    print(f"  State value: {value_random.item():.4f}")

    print(f"\nPretrained Model:")
    print(f"  Action probs: {probs_pretrained[0].tolist()}")
    print(f"  State value: {value_pretrained.item():.4f}")

    # 输出应该不同（证明权重加载有效）
    outputs_different = not torch.allclose(probs_random, probs_pretrained, atol=1e-6)
    print(f"\nOutputs are different: {outputs_different} (proves weights were loaded)")


def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("Checkpoint Loading Comprehensive Test")
    print("=" * 70)

    all_passed = True

    # Test 1: 查找所有 checkpoints
    checkpoints = test_find_all_checkpoints()

    # Test 2: 测试每个模型的权重加载
    print("\n")
    for model_name, checkpoint_path in checkpoints.items():
        if checkpoint_path:
            success = test_load_weights(model_name, checkpoint_path)
            all_passed = all_passed and success
        else:
            print(f"\n[SKIP] {model_name}: No checkpoint found")

    # Test 3: 自动加载功能
    success = test_auto_load()
    all_passed = all_passed and success

    # Test 4: 对比测试
    compare_random_vs_pretrained()

    # 汇总
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)

    if all_passed:
        print("[PASS] All tests PASSED!")
        print("Checkpoint loading is working correctly.")
    else:
        print("[FAIL] Some tests FAILED!")

    print("=" * 70)


if __name__ == '__main__':
    main()
