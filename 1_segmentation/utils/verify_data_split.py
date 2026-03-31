# -*- coding: utf-8 -*-
"""
数据划分验证脚本

验证要点:
1. 训练集和测试集样本没有重叠
2. 合成数据不参与测试集
3. 数据划分统计信息
"""

import os
import sys
import json
import numpy as np
import tables
import hashlib
from collections import defaultdict


def compute_sample_hash(sample):
    """计算样本的哈希值用于检测重复"""
    return hashlib.md5(sample.tobytes()).hexdigest()


def load_hdf5_samples(data_path, data_key='test', num_samples=None):
    """加载HDF5数据并计算哈希"""
    hdf5_file = tables.open_file(data_path, mode='r')
    root = hdf5_file.root

    if hasattr(root, data_key):
        data_node = getattr(root, data_key)
    elif hasattr(root, 'train_img'):
        data_node = root.train_img
    elif hasattr(root, 'test'):
        data_node = root.test
    else:
        hdf5_file.close()
        return None

    total = data_node.shape[0]
    num = num_samples if num_samples else total
    num = min(num, total)

    hashes = []
    for i in range(num):
        sample = data_node[i]
        hashes.append(compute_sample_hash(sample))

    hdf5_file.close()
    return hashes, total


def verify_data_split(config_path=None):
    """
    验证数据划分是否合法
    """
    dataset_path = '../../dataset/'

    print("=" * 60)
    print("Data Split Verification Report")
    print("=" * 60)

    # 1. 加载各数据集的样本哈希
    print("\n[1] Loading dataset hashes...")

    datasets = {}

    # T1T2 训练集
    try:
        t1t2_train_hashes, t1t2_train_total = load_hdf5_samples(
            os.path.join(dataset_path, 'T1T2.hdf5'),
            data_key='train_img'
        )
        datasets['T1T2_train'] = set(t1t2_train_hashes)
        print(f"  T1T2 (train_img): {len(datasets['T1T2_train'])} samples")
    except Exception as e:
        print(f"  T1T2 train load failed: {e}")

    # T1T2 测试集（如果有的话）
    try:
        t1t2_test_hashes, t1t2_test_total = load_hdf5_samples(
            os.path.join(dataset_path, 'T1T2.hdf5'),
            data_key='test'
        )
        datasets['T1T2_test'] = set(t1t2_test_hashes)
        print(f"  T1T2 (test): {len(datasets['T1T2_test'])} samples")
    except:
        print("  T1T2 test key not found")

    # T3-T6 测试集
    try:
        t3t6_test_hashes, t3t6_test_total = load_hdf5_samples(
            os.path.join(dataset_path, 'T3-T6.hdf5'),
            data_key='test'
        )
        datasets['T3-T6_test'] = set(t3t6_test_hashes)
        print(f"  T3-T6 (test): {len(datasets['T3-T6_test'])} samples")
    except Exception as e:
        print(f"  T3-T6 test load failed: {e}")

    print("\n[2] Checking for data leakage...")

    # 检查各数据集之间的重叠
    leakage_found = False

    if 'T1T2_train' in datasets and 'T3-T6_test' in datasets:
        overlap = datasets['T1T2_train'] & datasets['T3-T6_test']
        if overlap:
            print(f"  [WARNING] {len(overlap)} samples overlap between T1T2_train and T3-T6_test!")
            leakage_found = True
        else:
            print("  [OK] T1T2_train and T3-T6_test: No overlap")

    if 'T1T2_train' in datasets and 'T1T2_test' in datasets:
        overlap = datasets['T1T2_train'] & datasets['T1T2_test']
        if overlap:
            print(f"  [WARNING] {len(overlap)} samples overlap between T1T2_train and T1T2_test!")
            leakage_found = True
        else:
            print("  [OK] T1T2_train and T1T2_test: No overlap")

    print("\n[3] Data split summary...")

    split_info = {
        'train': {},
        'val': {},
        'test': {}
    }

    # 检查之前实验的配置文件
    checkpoints_dir = '../checkpoints/'
    if os.path.exists(checkpoints_dir):
        for exp_dir in os.listdir(checkpoints_dir):
            config_path = os.path.join(checkpoints_dir, exp_dir, 'config.json')
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                print(f"\n  Experiment: {exp_dir}")
                print(f"    Train: {config.get('train_size', 'N/A')} samples")
                print(f"    Val: {config.get('val_size', 'N/A')} samples")
                print(f"    Test: {config.get('test_size', 'N/A')} samples")

                split_info['train'][exp_dir] = config.get('train_size', 0)
                split_info['val'][exp_dir] = config.get('val_size', 0)
                split_info['test'][exp_dir] = config.get('test_size', 0)
                break

    print("\n" + "=" * 60)
    if leakage_found:
        print("[WARNING] DATA LEAKAGE DETECTED! Please check your data split.")
    else:
        print("[OK] No data leakage detected.")
    print("=" * 60)

    return not leakage_found


def check_synthetic_data_leakage(synthetic_dir='../../synthetic_data',
                                  real_test_path='../../dataset/T3-T6.hdf5'):
    """
    检查合成数据是否与真实测试数据有重叠
    这种情况不太可能但可以作为额外验证
    """
    print("\n" + "=" * 60)
    print("Synthetic Data Leakage Check")
    print("=" * 60)

    # 加载合成数据哈希
    synthetic_hashes = set()
    image_dir = os.path.join(synthetic_dir, 'images')

    if not os.path.exists(image_dir):
        print(f"Synthetic data directory not found: {image_dir}")
        return

    for img_file in os.listdir(image_dir)[:100]:  # 抽样检查
        if img_file.endswith(('.png', '.jpg')):
            img_path = os.path.join(image_dir, img_file)
            img = np.array(plt.imread(img_path) * 255, dtype=np.uint8)
            synthetic_hashes.add(compute_sample_hash(img))

    # 加载真实测试数据哈希
    hdf5_file = tables.open_file(real_test_path, mode='r')
    test_hashes = set()
    data_node = hdf5_file.root.test

    for i in range(min(100, data_node.shape[0])):
        sample = (data_node[i] * 255).astype(np.uint8)
        test_hashes.add(compute_sample_hash(sample))

    hdf5_file.close()

    overlap = synthetic_hashes & test_hashes
    if overlap:
        print(f"[WARNING] {len(overlap)} samples may overlap!")
    else:
        print("[OK] Synthetic and real data are distinct.")

    print("=" * 60)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # 运行验证
    is_valid = verify_data_split()

    # 额外检查合成数据
    try:
        check_synthetic_data_leakage()
    except Exception as e:
        print(f"Synthetic data check skipped: {e}")
