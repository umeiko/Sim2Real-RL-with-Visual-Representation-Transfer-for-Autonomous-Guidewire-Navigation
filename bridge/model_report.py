# -*- coding: utf-8 -*-
"""
模型性能报告生成器

生成包含以下信息的报告:
- 参数量统计
- 推理速度 (FPS)
- 内存占用
- 计算量 (FLOPs)

用法:
    python model_report.py
"""

import time
import torch
import torch.nn as nn
from full_network import EncoderActorCritic


def count_flops(model, input_size=(1, 1, 256, 256)):
    """
    估算FLOPs (简单估算)
    使用hook记录卷积和全连接层的计算量
    """
    total_flops = 0

    def conv_hook(module, input, output):
        nonlocal total_flops
        # 卷积层 FLOPs = 2 * Cin * Cout * K * K * H * W
        if isinstance(module, nn.Conv2d):
            cin = module.in_channels
            cout = module.out_channels
            k = module.kernel_size[0]
            h, w = output.shape[2], output.shape[3]
            flops = 2 * cin * cout * k * k * h * w
            total_flops += flops

    def linear_hook(module, input, output):
        nonlocal total_flops
        # 全连接层 FLOPs = 2 * in_features * out_features
        flops = 2 * module.in_features * module.out_features
        total_flops += flops

    hooks = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    # 运行一次前向传播
    x = torch.randn(*input_size)
    with torch.no_grad():
        model(x)

    # 移除hooks
    for hook in hooks:
        hook.remove()

    return total_flops


def benchmark_model(model, input_size=(1, 1, 256, 256), num_runs=100, warmup=10):
    """
    基准测试模型推理速度

    Returns:
        avg_time_ms: 平均推理时间 (毫秒)
        fps: 每秒处理帧数
        std_time_ms: 标准差
    """
    model.eval()
    device = next(model.parameters()).device

    # 准备输入
    x = torch.randn(*input_size).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)

    # 同步GPU (如果使用)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # 正式测试
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(x)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # 转换为毫秒

    avg_time = sum(times) / len(times)
    std_time = (sum((t - avg_time) ** 2 for t in times) / len(times)) ** 0.5
    fps = 1000 / avg_time if avg_time > 0 else 0

    return avg_time, fps, std_time


def generate_report(encoder_type, encoder_params, use_aux, hidden_dim=2048, action_dim=5):
    """生成单个模型的报告"""
    print(f"\n{'='*70}")
    print(f"Model Report: {encoder_type.upper()}")
    print('='*70)

    # 创建模型
    print("\n[1] Model Creation")
    model = EncoderActorCritic(
        encoder_type=encoder_type,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        encoder_params=encoder_params,
        use_aux_layer=use_aux
    )

    # 参数量统计
    print("\n[2] Parameter Statistics")
    total_params = sum(p.numel() for p in model.parameters())
    encoder_params_count = sum(p.numel() for p in model.encoder.parameters())
    head_params = total_params - encoder_params_count

    # 计算模型大小 (MB)
    param_size_mb = total_params * 4 / (1024 ** 2)  # float32 = 4 bytes

    print(f"  Total Parameters:     {total_params:>15,}")
    print(f"  Encoder Parameters:   {encoder_params_count:>15,} ({encoder_params_count/total_params*100:.1f}%)")
    print(f"  AC Head Parameters:   {head_params:>15,} ({head_params/total_params*100:.1f}%)")
    print(f"  Model Size (FP32):    {param_size_mb:>14.2f} MB")

    # FLOPs估算
    print("\n[3] Computational Complexity")
    try:
        flops = count_flops(model, input_size=(1, 1, 256, 256))
        gflops = flops / 1e9
        print(f"  Estimated FLOPs:      {flops:>15,} ({gflops:.3f} GFLOPs)")
    except Exception as e:
        print(f"  FLOPs estimation failed: {e}")

    # 推理速度测试
    print("\n[4] Inference Speed Benchmark")
    print("  Testing with 256x256 single channel input...")

    # CPU测试
    model_cpu = model.cpu()
    avg_time_cpu, fps_cpu, std_cpu = benchmark_model(
        model_cpu, input_size=(1, 1, 256, 256), num_runs=50, warmup=5
    )

    print(f"\n  CPU (Single Thread):")
    print(f"    Average Time:       {avg_time_cpu:>10.2f} ms")
    print(f"    Std Deviation:      {std_cpu:>10.2f} ms")
    print(f"    FPS:                {fps_cpu:>10.2f}")

    # GPU测试 (如果可用)
    if torch.cuda.is_available():
        model_gpu = model.cuda()
        avg_time_gpu, fps_gpu, std_gpu = benchmark_model(
            model_gpu, input_size=(1, 1, 256, 256), num_runs=100, warmup=20
        )

        print(f"\n  GPU (CUDA):")
        print(f"    Average Time:       {avg_time_gpu:>10.2f} ms")
        print(f"    Std Deviation:      {std_gpu:>10.2f} ms")
        print(f"    FPS:                {fps_gpu:>10.2f}")
        print(f"    Speedup vs CPU:     {avg_time_cpu/avg_time_gpu:>10.2f}x")
    else:
        print(f"\n  GPU: Not available")

    # 批量推理测试
    print("\n[5] Batch Inference Test")
    batch_sizes = [1, 4, 8, 16]
    print(f"  {'Batch Size':>12} | {'Time (ms)':>12} | {'FPS':>12}")
    print(f"  {'-'*12}-+-{'-'*12}-+-{'-'*12}")

    for bs in batch_sizes:
        try:
            avg_t, fps, _ = benchmark_model(
                model_cpu, input_size=(bs, 1, 256, 256), num_runs=20, warmup=5
            )
            # 计算单样本平均时间和总吞吐量
            time_per_sample = avg_t / bs
            print(f"  {bs:>12} | {avg_t:>12.2f} | {bs*1000/avg_t:>12.2f}")
        except Exception as e:
            print(f"  {bs:>12} | {'FAILED':>12} | {'-':>12}")

    # 决策延迟测试 (关键指标)
    print("\n[6] Decision Latency Test")
    print("  Measuring time for action selection (includes all overhead)...")

    # 确保模型在CPU上
    model_cpu = model.cpu()
    model_cpu.eval()
    x_test = torch.randn(1, 1, 256, 256)

    # 预热
    for _ in range(10):
        _, _, _ = model_cpu.select_action(x_test[0])

    # 正式测试
    decision_times = []
    for _ in range(100):
        start = time.perf_counter()
        action, prob, value = model_cpu.select_action(x_test[0])
        end = time.perf_counter()
        decision_times.append((end - start) * 1000)

    avg_decision_time = sum(decision_times) / len(decision_times)
    decision_fps = 1000 / avg_decision_time

    print(f"    Average Decision Time:  {avg_decision_time:>10.2f} ms")
    print(f"    Decision FPS:           {decision_fps:>10.2f}")

    # 输出验证
    print("\n[7] Output Validation")
    x_val = torch.randn(2, 1, 256, 256)
    model_cpu.eval()
    with torch.no_grad():
        probs, values = model_cpu(x_val)

    print(f"  Action Probabilities Shape: {probs.shape}")
    print(f"  State Values Shape:         {values.shape}")
    print(f"  Probabilities Sum:          {probs.sum(dim=-1).tolist()}")
    print(f"  Value Range:                [{values.min():.3f}, {values.max():.3f}]")

    print(f"\n{'='*70}")

    return {
        'model_type': encoder_type,
        'total_params': total_params,
        'model_size_mb': param_size_mb,
        'cpu_fps': fps_cpu,
        'decision_fps': decision_fps,
    }


def main():
    """主函数 - 生成所有模型的报告"""
    print("="*70)
    print("Actor-Critic Model Performance Report")
    print("="*70)
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available:  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device:     {torch.cuda.get_device_name(0)}")
    print(f"Input Size:      256x256 (Single Channel)")
    print("="*70)

    # 测试配置
    configs = [
        ('deeplabv3plus', {'backbone': 'resnet50', 'pretrained': False}, True),
        ('mobilenetv2', {'width_mult': 1.0, 'pretrained': False}, True),
        ('fcn_lite', {'variant': 'fcn8s', 'base_channels': 32}, False),
        ('unet', {'bilinear': True}, True),
    ]

    all_results = []

    for encoder_type, params, use_aux in configs:
        try:
            result = generate_report(encoder_type, params, use_aux)
            all_results.append(result)
        except Exception as e:
            print(f"\nError generating report for {encoder_type}: {e}")
            import traceback
            traceback.print_exc()

    # 汇总表格
    print("\n" + "="*70)
    print("Summary Comparison Table")
    print("="*70)

    print(f"\n{'Model':<20} {'Params (M)':<15} {'Size (MB)':<12} {'CPU FPS':<12} {'Decision FPS':<12}")
    print("-"*70)

    for r in all_results:
        params_m = r['total_params'] / 1e6
        print(f"{r['model_type']:<20} {params_m:<15.2f} {r['model_size_mb']:<12.2f} "
              f"{r['cpu_fps']:<12.2f} {r['decision_fps']:<12.2f}")

    print("\n" + "="*70)
    print("Report Generation Complete")
    print("="*70)


if __name__ == '__main__':
    main()
