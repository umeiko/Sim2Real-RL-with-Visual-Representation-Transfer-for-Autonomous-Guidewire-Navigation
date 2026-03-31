# -*- coding: utf-8 -*-
"""
Swin-UNet: Unet-like Pure Transformer for Medical Image Segmentation
基于Swin Transformer的分割网络

参考论文: Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation (ICCV 2021 Workshop)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class PatchEmbedding(nn.Module):
    """
    图像分块嵌入
    输入: (B, C, H, W)
    输出: (B, H/patch_size * W/patch_size, embed_dim)
    """
    def __init__(self, img_size=256, patch_size=4, in_channels=1, embed_dim=96):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        x = self.norm(x)
        return x


class WindowAttention(nn.Module):
    """
    窗口多头自注意力 (W-MSA)
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads))

        # 计算相对位置索引
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # 添加相对位置偏置
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
            self.window_size ** 2, self.window_size ** 2, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin Transformer块，包含W-MSA和SW-MSA
    """
    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "输入特征尺寸不匹配"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # 循环移位
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # 分割窗口
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=None)

        # 合并窗口
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # 反向循环移位
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class Mlp(nn.Module):
    """MLP模块"""
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


def window_partition(x, window_size):
    """
    将特征图分割成窗口
    输入: (B, H, W, C)
    输出: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    将窗口合并回特征图
    输入: (num_windows*B, window_size, window_size, C)
    输出: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class PatchMerging(nn.Module):
    """
    下采样层，用于编码器
    输入: (B, H*W, C)
    输出: (B, H/2*W/2, 2*C)
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W, "输入特征尺寸不匹配"
        assert H % 2 == 0 and W % 2 == 0, "特征图尺寸必须是2的倍数"

        x = x.view(B, H, W, C)

        # 分割成4个部分
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)

        x = self.norm(x)
        x = self.reduction(x)

        return x


class PatchExpanding(nn.Module):
    """
    上采样层，用于解码器
    输入: (B, H*W, C)
    输出: (B, 2*H*2*W, C/2)
    """
    def __init__(self, dim, dim_scale=2):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2*dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = nn.LayerNorm(dim // dim_scale)

    def forward(self, x, H, W):
        x = self.expand(x)
        B, L, C = x.shape
        assert L == H * W, "输入特征尺寸不匹配"

        x = x.view(B, H, W, C)
        x = rearrange(x, 'b h w (p1 p2 c) -> b (h p1) (w p2) c', p1=2, p2=2, c=C//4)
        x = x.view(B, -1, C//4)
        x = self.norm(x)

        return x


class BasicLayer(nn.Module):
    """
    Swin Transformer基础层，包含多个Swin Transformer块
    """
    def __init__(self, dim, depth, num_heads, window_size=7,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., downsample=None):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.window_size = window_size

        # 构建Swin Transformer块
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path)
            for i in range(depth)])

        # 下采样层
        if downsample is not None:
            self.downsample = downsample(dim=dim)
        else:
            self.downsample = None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        if self.downsample is not None:
            x_down = self.downsample(x, H, W)
            H_d, W_d = H // 2, W // 2
            return x, H, W, x_down, H_d, W_d
        else:
            return x, H, W, x, H, W


class BasicLayerUp(nn.Module):
    """
    Swin Transformer解码器层（上采样后处理）
    包含跳跃连接融合和Transformer块处理
    """
    def __init__(self, dim, out_dim, skip_dim, depth, num_heads, window_size=7,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., upsample=True):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.depth = depth

        # 上采样层（先上采样）
        if upsample:
            self.upsample = PatchExpanding(dim, dim_scale=2)
            # 上采样后维度减半: dim -> dim/2
            up_dim = dim // 2
        else:
            self.upsample = None
            up_dim = dim

        # 跳跃连接投影 - 将skip_dim投影到out_dim
        self.skip_linear = nn.Linear(skip_dim, out_dim)
        # 上采样特征投影 - 将up_dim投影到out_dim
        self.up_linear = nn.Linear(up_dim, out_dim)

        # 构建Swin Transformer块（在out_dim维度上操作）
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=out_dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path)
            for i in range(depth)])

    def forward(self, x, skip, H, W):
        # 先上采样
        if self.upsample is not None:
            x = self.upsample(x, H, W)
            H, W = H * 2, W * 2

        # 跳跃连接融合 - 分别投影后相加
        x = self.up_linear(x) + self.skip_linear(skip)

        # Transformer处理
        for blk in self.blocks:
            x = blk(x, H, W)

        return x, H, W


class SwinUNet(nn.Module):
    """
    Swin-UNet分割网络
    纯Transformer架构的U型分割网络

    输入: (B, n_channels, img_size, img_size)，默认img_size=256
    输出: (B, n_classes, img_size, img_size)
    """
    def __init__(self, img_size=256, patch_size=4, in_channels=1, num_classes=2,
                 embed_dim=96, depths=[2, 2, 2, 2], num_heads=[3, 6, 12, 24],
                 window_size=8, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1):
        """
        Args:
            img_size: 输入图像尺寸
            patch_size: Patch大小
            in_channels: 输入通道数
            num_classes: 分割类别数
            embed_dim: 初始嵌入维度
            depths: 每个编码器层的深度
            num_heads: 每个层的注意力头数
            window_size: 窗口注意力大小
            mlp_ratio: MLP隐藏层比例
            qkv_bias: 是否使用QKV偏置
            drop_rate: Dropout率
            attn_drop_rate: 注意力Dropout率
            drop_path_rate: 随机深度率
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mlp_ratio = mlp_ratio

        # Patch Embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim)
        patches_resolution = self.patch_embed.grid_size

        # 随机深度衰减规则
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 编码器层
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None)
            self.layers.append(layer)

        # Bottleneck（只包含Transformer块，无上采样）
        self.bottleneck = nn.ModuleList([
            SwinTransformerBlock(
                dim=int(embed_dim * 2 ** (self.num_layers - 1)),
                num_heads=num_heads[-1],
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:-1]):sum(depths)][i] if isinstance(dpr, list) else dpr)
            for i in range(depths[-1])])

        # 解码器层
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers - 1, 0, -1):
            layer_up = BasicLayerUp(
                dim=int(embed_dim * 2 ** i_layer),          # 输入维度
                out_dim=int(embed_dim * 2 ** (i_layer - 1)), # 输出维度（等于对应编码器层）
                skip_dim=int(embed_dim * 2 ** (i_layer - 1)), # 跳跃连接维度
                depth=depths[i_layer],
                num_heads=num_heads[i_layer-1],  # 使用对应编码器层的头数
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                upsample=True)
            self.layers_up.append(layer_up)

        # 最后一层上采样到原始分辨率（需要x4上采样：从H/4到H）
        self.norm_up = nn.LayerNorm(embed_dim)
        self.up = nn.Sequential(
            # 第一次x2上采样
            nn.Conv2d(embed_dim, embed_dim * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
            # 第二次x2上采样
            nn.Conv2d(embed_dim, embed_dim * 4, 3, 1, 1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )

        # 输出层
        self.output = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

        # 权重初始化
        self.apply(self._init_weights)
        # 特别初始化输出层为0，确保初始预测是均匀的
        nn.init.constant_(self.output.weight, 0)
        nn.init.constant_(self.output.bias, 0)

    def _init_weights(self, m):
        """Swin Transformer权重初始化"""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B, C, H, W = x.shape

        # Patch Embedding
        x = self.patch_embed(x)  # (B, H/patch_size * W/patch_size, embed_dim)
        H_p, W_p = self.patch_embed.grid_size, self.patch_embed.grid_size

        # 编码器
        skip_connections = []
        for i, layer in enumerate(self.layers):
            x, H_p, W_p, x_down, H_d, W_d = layer(x, H_p, W_p)
            skip_connections.append(x)
            x = x_down
            H_p, W_p = H_d, W_d

        # Bottleneck处理
        for blk in self.bottleneck:
            x = blk(x, H_p, W_p)

        # 解码器（带跳跃连接）
        for i, layer_up in enumerate(self.layers_up):
            skip = skip_connections[-(i+2)]
            x, H_p, W_p = layer_up(x, skip, H_p, W_p)

        x = self.norm_up(x)
        x = x.transpose(1, 2).view(B, self.embed_dim, H_p, W_p)

        # 最终上采样到原始分辨率
        x = self.up(x)
        x = self.output(x)

        return x


# 模型配置信息
MODEL_CONFIG = {
    'name': 'SwinUNet',
    'description': '基于Swin Transformer的U型分割网络，纯Transformer架构',
    'input_size': (256, 256),
    'params': {
        'img_size': {'type': int, 'default': 256, 'description': '输入图像尺寸'},
        'patch_size': {'type': int, 'default': 4, 'description': 'Patch大小'},
        'in_channels': {'type': int, 'default': 1, 'description': '输入通道数'},
        'num_classes': {'type': int, 'default': 2, 'description': '输出类别数'},
        'embed_dim': {'type': int, 'default': 96, 'description': '初始嵌入维度'},
        'depths': {'type': list, 'default': [2, 2, 2, 2], 'description': '每个编码器层的深度'},
        'num_heads': {'type': list, 'default': [3, 6, 12, 24], 'description': '每个层的注意力头数'},
        'window_size': {'type': int, 'default': 8, 'description': '窗口注意力大小'},
        'mlp_ratio': {'type': float, 'default': 4.0, 'description': 'MLP隐藏层比例'},
        'drop_rate': {'type': float, 'default': 0.0, 'description': 'Dropout率'},
        'attn_drop_rate': {'type': float, 'default': 0.0, 'description': '注意力Dropout率'},
        'drop_path_rate': {'type': float, 'default': 0.1, 'description': '随机深度率'}
    }
}


# 兼容性接口（与项目其他模型保持一致）
def Swin_UNet(n_channels=1, n_classes=2, img_size=256, **kwargs):
    """
    创建Swin-UNet模型的便捷函数
    参数名与项目其他模型保持一致
    """
    # 移除bilinear参数（Swin-UNet不使用）
    kwargs.pop('bilinear', None)
    return SwinUNet(
        img_size=img_size,
        in_channels=n_channels,
        num_classes=n_classes,
        **kwargs
    )


# 为了兼容训练脚本中的模型创建方式，重命名参数
class SwinUNetWrapper(SwinUNet):
    """
    Swin-UNet包装器，提供与项目其他模型一致的接口
    """
    def __init__(self, n_channels=1, n_classes=2, bilinear=True, **kwargs):
        # bilinear参数被忽略（Swin-UNet不使用），仅为了保持API兼容
        super().__init__(
            in_channels=n_channels,
            num_classes=n_classes,
            **kwargs
        )
