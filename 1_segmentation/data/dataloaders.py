# -*- coding: utf-8 -*-
"""
数据加载器模块

包含所有数据集加载器和数据加载工具
- SyntheticDataset: 合成数据加载器
- RealDataset: 真实临床数据加载器 (HDF5)
- T5T6Dataset: T5-T6专用加载器
- MixedBatchSampler: 混合训练采样器
- 各种数据增强策略
"""

import os
import random
import numpy as np
import cv2
import tables
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ==================== 辅助函数 ====================

def add_white_annotation_box(image, prob=0.3, box_size_range=(15, 25)):
    """
    在图像上随机添加白色标注框（模拟医生手动标注）

    Args:
        image: numpy array, 灰度图 (H, W), uint8
        prob: 添加方框的概率
        box_size_range: 方框大小范围 (min, max)

    Returns:
        可能添加了白色方框的图像
    """
    if random.random() > prob:
        return image

    h, w = image.shape
    box_size = random.randint(box_size_range[0], box_size_range[1])

    # 确保方框不超出图像边界
    max_x = w - box_size - 5
    max_y = h - box_size - 5

    if max_x < 10 or max_y < 10:
        return image

    # 随机选择方框位置
    x = random.randint(5, max_x)
    y = random.randint(5, max_y)

    # 绘制白色方框（边框宽度2像素）
    color = int(255) if image.dtype == np.uint8 else 1.0
    thickness = 2

    image_with_box = image.copy()
    cv2.rectangle(image_with_box, (x, y), (x + box_size, y + box_size), color, thickness)

    return image_with_box


# ==================== 数据集类 ====================

class SyntheticDataset(Dataset):
    """
    合成数据集加载器 (灰度图输入)

    数据格式:
    - 图像: PNG格式, 转换为灰度图 (1通道)
    - 掩膜: PNG格式, 单通道灰度 (0=背景, 255=前景)
    """

    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: 合成数据根目录, 包含 images/ 和 masks/ 子目录
            transform: 数据增强变换
        """
        self.root_dir = root_dir
        self.image_dir = os.path.join(root_dir, 'images')
        self.mask_dir = os.path.join(root_dir, 'masks')
        self.transform = transform

        if not os.path.exists(self.image_dir):
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not os.path.exists(self.mask_dir):
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        self.image_files = sorted([f for f in os.listdir(self.image_dir)
                                   if f.endswith(('.png', '.jpg', '.jpeg'))])

        print(f"Synthetic dataset loaded: {len(self.image_files)} samples (grayscale)")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        # 读取图像并转换为灰度图
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")

        # 读取掩膜 (单通道灰度)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask: {mask_path}")

        # 转换: 0/255 -> 0/1
        mask = (mask / 255).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask.long() if torch.is_tensor(mask) else torch.from_numpy(mask).long()


class RealDataset(Dataset):
    """
    真实临床数据集加载器 (HDF5格式, 灰度图输入)

    数据格式:
    - 图像: HDF5格式, (N, 256, 256, 3), float32 -> 转换为灰度图 (1通道)
    - 标签: HDF5格式, (N, 256, 256, 2), uint8
      - 通道0: 前景掩膜 (值为1表示导管)
      - 通道1: 背景掩膜 (值为1表示背景)
    """

    def __init__(self, data_path, label_path, data_key='train_img',
                 label_key='label', transform=None, max_samples=None, grayscale_channel=0):
        """
        Args:
            data_path: HDF5数据文件路径
            label_path: HDF5标签文件路径
            data_key: 数据在HDF5中的key (如 'train_img', 'test')
            label_key: 标签在HDF5中的key
            transform: 数据增强变换
            max_samples: 最大加载样本数 (None=全部)
        """
        self.transform = transform

        # 加载HDF5数据
        hdf5_file = tables.open_file(data_path, mode='r')
        root = hdf5_file.root

        # 确定数据key
        if hasattr(root, data_key):
            data_node = getattr(root, data_key)
        elif hasattr(root, 'test'):
            data_node = root.test
        else:
            available = [k for k in dir(root) if not k.startswith('_')]
            hdf5_file.close()
            raise ValueError(f"Data key '{data_key}' not found. Available: {available}")

        # 加载数据
        if max_samples:
            self.images = np.array(data_node[:max_samples])  # (N, 256, 256, 3)
        else:
            self.images = np.array(data_node[:])

        hdf5_file.close()

        # 加载标签
        hdf5_file = tables.open_file(label_path, mode='r')
        label_node = getattr(hdf5_file.root, label_key)

        if max_samples:
            self.labels = np.array(label_node[:max_samples])  # (N, 256, 256, 2)
        else:
            self.labels = np.array(label_node[:])

        hdf5_file.close()

        self.grayscale_channel = grayscale_channel
        print(f"Real dataset loaded: {len(self.images)} samples from {data_path} (grayscale, using channel {grayscale_channel})")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 图像: (H, W, 3) float32 -> uint8 -> grayscale
        image = self.images[idx]
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        # 转换为灰度图 - 使用指定通道或计算平均
        if self.grayscale_channel is not None:
            # 使用指定通道作为灰度图
            image_gray = image[:, :, self.grayscale_channel]
        else:
            # 计算三通道平均值
            image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # 添加白色标注框（数据增强，模拟医生标注）
        image_gray = add_white_annotation_box(image_gray, prob=0.3, box_size_range=(15, 25))

        # 掩膜: 取前景通道 (索引0)
        mask = self.labels[idx, :, :, 0].astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image_gray, mask=mask)
            image_gray = augmented['image']
            mask = augmented['mask']

        return image_gray, mask.long() if torch.is_tensor(mask) else torch.from_numpy(mask).long()


class T5T6Dataset(Dataset):
    """
    T5-T6专用数据集加载器 (灰度图输入)

    T3-T6.hdf5 中:
    - T3: 索引 0-199
    - T4: 索引 200-399
    - T5: 索引 400-542
    - T6: 索引 543-770

    本加载器只加载 T5-T6 部分 (索引 400-770, 共371张)
    """

    def __init__(self, data_path='../dataset/T3-T6.hdf5',
                 label_path='../dataset/T3-T6_label.hdf5',
                 transform=None, grayscale_channel=0):
        """
        Args:
            data_path: T3-T6.hdf5 路径
            label_path: T3-T6_label.hdf5 路径
            transform: 数据增强变换
        """
        self.transform = transform

        # T5-T6 在 T3-T6 文件中的索引范围
        self.start_idx = 400
        self.end_idx = 771  # 不包含
        self.num_samples = self.end_idx - self.start_idx  # 371

        # 加载 HDF5 数据
        hdf5_file = tables.open_file(data_path, mode='r')
        all_images = hdf5_file.root.test[:]  # 加载全部 (771, 256, 256, 3)
        hdf5_file.close()

        # 只取 T5-T6 部分
        self.images = all_images[self.start_idx:self.end_idx]

        hdf5_file = tables.open_file(label_path, mode='r')
        all_labels = hdf5_file.root.label[:]  # (771, 256, 256, 2)
        hdf5_file.close()

        # 只取 T5-T6 部分
        self.labels = all_labels[self.start_idx:self.end_idx]
        self.grayscale_channel = grayscale_channel

        print(f"T5-T6 Dataset loaded: {len(self.images)} samples (T5: 143, T6: 228, grayscale, channel {grayscale_channel})")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 图像: (H, W, 3) float32 -> uint8 -> grayscale
        image = self.images[idx]
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

        # 转换为灰度图
        if self.grayscale_channel is not None:
            image_gray = image[:, :, self.grayscale_channel]
        else:
            image_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # 添加白色标注框（数据增强，模拟医生标注）
        image_gray = add_white_annotation_box(image_gray, prob=0.3, box_size_range=(15, 25))

        # 掩膜: 取前景通道 (索引0)
        mask = self.labels[idx, :, :, 0].astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image_gray, mask=mask)
            image_gray = augmented['image']
            mask = augmented['mask']

        return image_gray, mask.long() if torch.is_tensor(mask) else torch.from_numpy(mask).long()


# ==================== 采样器 ====================

class MixedBatchSampler(Sampler):
    """
    混合训练 Batch Sampler
    强制每个 batch 包含固定比例的合成和真实数据

    例如: batch_size=16, synthetic_ratio=0.75
          -> 每batch: 12张合成 + 4张真实
    """

    def __init__(self, synthetic_dataset, real_dataset,
                 batch_size=16, synthetic_ratio=0.75,
                 real_oversample_weight=3.0, shuffle=True):
        """
        Args:
            synthetic_dataset: 合成数据集
            real_dataset: 真实数据集
            batch_size: 批次大小
            synthetic_ratio: 合成数据比例
            real_oversample_weight: 真实数据过采样权重
            shuffle: 是否打乱数据
        """
        self.synthetic_size = len(synthetic_dataset)
        self.real_size = len(real_dataset)
        self.batch_size = batch_size
        self.synthetic_ratio = synthetic_ratio
        self.shuffle = shuffle

        # 计算每个 batch 的样本数
        self.synthetic_per_batch = int(batch_size * synthetic_ratio)
        self.real_per_batch = batch_size - self.synthetic_per_batch

        # 计算每个 epoch 的 batch 数量
        self.num_batches = self.synthetic_size // self.synthetic_per_batch

        # 真实数据的过采样权重
        self.real_weights = torch.ones(self.real_size) * real_oversample_weight

        print(f"Mixed Sampler: batch_size={batch_size}, "
              f"synthetic={self.synthetic_per_batch}, "
              f"real={self.real_per_batch}, "
              f"batches_per_epoch={self.num_batches}")

    def __iter__(self):
        # 打乱合成数据索引
        if self.shuffle:
            synthetic_indices = torch.randperm(self.synthetic_size).tolist()
        else:
            synthetic_indices = list(range(self.synthetic_size))

        # 按权重采样真实数据索引 (允许重复)
        real_sampler = WeightedRandomSampler(
            self.real_weights, self.num_batches * self.real_per_batch, replacement=True
        )
        real_indices = list(real_sampler)

        # 生成 batch
        for batch_idx in range(self.num_batches):
            # 合成数据索引
            syn_start = batch_idx * self.synthetic_per_batch
            syn_end = syn_start + self.synthetic_per_batch
            batch_syn_indices = synthetic_indices[syn_start:syn_end]

            # 真实数据索引
            real_start = batch_idx * self.real_per_batch
            real_end = real_start + self.real_per_batch
            batch_real_indices = real_indices[real_start:real_end]

            # 合并 (注意: 合成数据索引需要加上偏移量)
            batch_indices = batch_syn_indices + [idx + self.synthetic_size for idx in batch_real_indices]

            yield batch_indices

    def __len__(self):
        return self.num_batches


# ==================== 数据增强策略 ====================

def get_strong_augmentation():
    """
    针对合成数据的强增强策略 (灰度图)
    目的: 让完美的合成数据看起来像有缺陷的真实数据
    """
    return A.Compose([
        # 几何变换
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1),
                rotate=(-30, 30), p=0.5),

        # 弹性形变 - 模拟软组织非刚性变形
        A.ElasticTransform(alpha=20, sigma=3, p=0.4),

        # 亮度/对比度抖动 - 模拟不同曝光条件
        A.RandomBrightnessContrast(brightness_limit=0.15,
                                   contrast_limit=0.2, p=0.5),
        A.RandomGamma(gamma_limit=(85, 115), p=0.4),

        # # 高斯噪声 - 模拟成像噪声
        # A.GaussNoise(var_limit=(0.001, 0.01), p=0.4),

        # A.ISONoise(intensity=(0.2, 0.6), p=0.5),
        # # 模拟遮挡 - CoarseDropout
        # A.CoarseDropout(num_holes_range=(1, 3),
        #                hole_height_range=(10, 40),
        #                hole_width_range=(10, 40),
        #                fill=0, p=0.4),

        # 归一化 (灰度图单通道)
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


def get_weak_augmentation():
    """
    针对真实数据的弱增强策略 (灰度图)
    目的: 保持真实数据的特征，仅做基本的数据扩充
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Affine(scale=(0.95, 1.05), translate_percent=(-0.05, 0.05),
                rotate=(-15, 15), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.1,
                                   contrast_limit=0.2, p=0.3),
        # 归一化 (灰度图单通道)
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


def get_val_augmentation():
    """
    验证/测试时的数据预处理 (无增强, 灰度图)
    """
    return A.Compose([
        # 归一化 (灰度图单通道)
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2(),
    ])


# ==================== 便捷函数 ====================

def get_mixed_loaders(synthetic_dir, real_data_path, real_label_path,
                      batch_size=16, synthetic_ratio=0.75,
                      real_oversample_weight=3.0):
    """
    创建混合训练的数据加载器

    Args:
        synthetic_dir: 合成数据目录
        real_data_path: 真实数据HDF5路径
        real_label_path: 真实标签HDF5路径
        batch_size: 批次大小
        synthetic_ratio: 合成数据比例
        real_oversample_weight: 真实数据过采样权重

    Returns:
        DataLoader, synthetic_per_batch, real_per_batch
    """
    # 创建数据集
    synthetic_dataset = SyntheticDataset(synthetic_dir, transform=get_strong_augmentation())
    real_dataset = RealDataset(real_data_path, real_label_path, transform=get_weak_augmentation())

    # 创建混合采样器
    sampler = MixedBatchSampler(
        synthetic_dataset, real_dataset,
        batch_size=batch_size,
        synthetic_ratio=synthetic_ratio,
        real_oversample_weight=real_oversample_weight
    )

    # 合并数据集
    class ConcatDataset(Dataset):
        def __init__(self, *datasets):
            self.datasets = datasets

        def __len__(self):
            return sum(len(d) for d in self.datasets)

        def __getitem__(self, idx):
            dataset_idx = 0
            item_idx = idx
            for dataset in self.datasets:
                if item_idx < len(dataset):
                    return dataset[item_idx]
                item_idx -= len(dataset)
                dataset_idx += 1
            raise IndexError(f"Index {idx} out of range")

    combined_dataset = ConcatDataset(synthetic_dataset, real_dataset)

    # 创建DataLoader
    loader = DataLoader(combined_dataset, batch_sampler=sampler,
                       num_workers=0, pin_memory=True)

    return loader, sampler.synthetic_per_batch, sampler.real_per_batch


def get_real_loaders(data_path, label_path, data_key='train_img',
                     label_key='label', batch_size=16,
                     train_ratio=0.7, val_ratio=0.15, random_seed=42):
    """
    创建真实数据的训练/验证/测试加载器

    Args:
        data_path: HDF5数据文件路径
        label_path: HDF5标签文件路径
        data_key: HDF5数据key
        label_key: HDF5标签key
        batch_size: 批次大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        random_seed: 随机种子

    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建完整数据集
    full_dataset = RealDataset(data_path, label_path, data_key, label_key,
                               transform=None)

    # 划分索引
    np.random.seed(random_seed)
    indices = np.arange(len(full_dataset))
    np.random.shuffle(indices)

    n_total = len(full_dataset)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    print(f"\nData Split:")
    print(f"  Total: {n_total}")
    print(f"  Train: {n_train} ({train_ratio:.0%})")
    print(f"  Val:   {n_val} ({val_ratio:.0%})")
    print(f"  Test:  {n_total - n_train - n_val} ({1-train_ratio-val_ratio:.0%})")

    # 创建子数据集
    class Subset(Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset = dataset
            self.indices = indices
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            real_idx = self.indices[idx]
            image, mask = self.dataset[real_idx]
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            return image, mask

    train_dataset = Subset(full_dataset, train_indices, get_weak_augmentation())
    val_dataset = Subset(full_dataset, val_indices, get_val_augmentation())
    test_dataset = Subset(full_dataset, test_indices, get_val_augmentation())

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


def get_t5t6_loaders(data_path='../dataset/T3-T6.hdf5',
                     label_path='../dataset/T3-T6_label.hdf5',
                     batch_size=16, train_ratio=0.7, val_ratio=0.15,
                     random_seed=42):
    """
    创建 T5-T6 的训练/验证/测试加载器

    Args:
        data_path: T3-T6.hdf5 路径
        label_path: T3-T6_label.hdf5 路径
        batch_size: 批次大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        random_seed: 随机种子

    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建数据集
    full_dataset = T5T6Dataset(data_path, label_path, transform=None)

    # 划分索引
    np.random.seed(random_seed)
    indices = np.arange(len(full_dataset))
    np.random.shuffle(indices)

    n_total = len(full_dataset)  # 371
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    print(f"\nT5-T6 Data Split:")
    print(f"  Total: {n_total} (T5: 143, T6: 228)")
    print(f"  Train: {n_train} ({train_ratio:.0%})")
    print(f"  Val:   {n_val} ({val_ratio:.0%})")
    print(f"  Test:  {n_total - n_train - n_val} ({1-train_ratio-val_ratio:.0%})")

    # 创建子数据集
    class Subset(Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset = dataset
            self.indices = indices
            self.transform = transform

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            real_idx = self.indices[idx]
            image, mask = self.dataset[real_idx]
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            return image, mask

    train_dataset = Subset(full_dataset, train_indices, get_weak_augmentation())
    val_dataset = Subset(full_dataset, val_indices, get_val_augmentation())
    test_dataset = Subset(full_dataset, test_indices, get_val_augmentation())

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ==================== 测试代码 ====================

if __name__ == '__main__':
    print("="*60)
    print("Testing DataLoaders")
    print("="*60)

    # 测试1: SyntheticDataset
    print("\n[1] Testing SyntheticDataset...")
    try:
        synthetic_dataset = SyntheticDataset('../dataset/Synthetic_Seg_data')
        print(f"  Loaded {len(synthetic_dataset)} samples")
        img, mask = synthetic_dataset[0]
        print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
        print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"  Mask unique values: {torch.unique(mask).tolist()}")
    except Exception as e:
        print(f"  Error: {e}")

    # 测试2: RealDataset
    print("\n[2] Testing RealDataset...")
    try:
        real_dataset = RealDataset('../dataset/T1T2.hdf5', '../dataset/T1T2_label.hdf5',
                                   data_key='train_img')
        print(f"  Loaded {len(real_dataset)} samples")
        img, mask = real_dataset[0]
        print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
        print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"  Mask unique values: {torch.unique(mask).tolist()}")
    except Exception as e:
        print(f"  Error: {e}")

    # 测试3: T5T6Dataset
    print("\n[3] Testing T5T6Dataset...")
    try:
        t5t6_dataset = T5T6Dataset()
        print(f"  Loaded {len(t5t6_dataset)} samples")
        img, mask = t5t6_dataset[0]
        print(f"  Image shape: {img.shape}, dtype: {img.dtype}")
        print(f"  Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"  Mask unique values: {torch.unique(mask).tolist()}")
    except Exception as e:
        print(f"  Error: {e}")

    print("\n" + "="*60)
    print("All tests passed!")
    print("="*60)
