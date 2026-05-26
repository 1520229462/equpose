#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Vector Neuron (VN) 层原语。

实现了 SO(3) 等变神经网络的核心构建块，所有操作都保持
张量的 3D 向量通道结构 (B, C, 3, N, ...)。

关键层：
- VNLinear: 等变线性层（只在特征维度 C 上做线性变换）
- VNLeakyReLU: 方向感知的 LeakyReLU
- VNBatchNorm: 基于向量范数的批归一化
- VNMaxPool: 方向感知的最大池化
- VNStdFeature / VNStdFeatureLin: 将等变特征投影到学习到的局部标架，提取不变特征
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
EPS = 1e-6


class VNLinear(nn.Module):
    """
    等变线性层。

    只在特征通道维度 C 上做可学习的线性映射，不触碰 3D 向量维度，
    从而保证 SO(3) 等变性。等价于对每个点独立地做 1x1 卷积。
    """
    def __init__(self, in_channels, out_channels):
        super(VNLinear, self).__init__()
        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, in_channels, 3, npoint, ...]
        --------
        x_out: point features of shape [B, out_channels, 3, npoint, ...]
        '''
        x_out = self.map_to_feat(x.transpose(1,-1)).transpose(1,-1)
        return x_out


class VNLeakyReLU(nn.Module):
    """
    方向感知的 VN LeakyReLU。

    与普通 LeakyReLU 直接在逐元素上操作不同，此版本通过可学习的
    方向向量 d 计算点积来确定激活方向：
    - 如果 x·d > 0:  输出 x（特征与方向一致，保持）
    - 如果 x·d <= 0: 输出 negative_slope * x（抑制反方向的特征）

    支持共享或独立的方向向量（share_nonlinearity）。
    """
    def __init__(self, in_channels, share_nonlinearity=False, negative_slope=0.2):
        super(VNLeakyReLU, self).__init__()
        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)
        self.negative_slope = negative_slope

    def forward(self, x):
        '''
        x: point features of shape [B, in_channels, 3, npoint, ...]
        --------
        x_out: 同形状输出
        '''
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)  # [B, in_channels or 1, 3, npoint, ...]
        dotprod = (x*d).sum(2, keepdim=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d*d).sum(2, keepdim=True)
        x_out = self.negative_slope * x + (1-self.negative_slope) * (mask*x + (1-mask)*(x-(dotprod/(d_norm_sq+EPS))*d))
        return x_out


class VNBatchNorm(nn.Module):
    """
    基于向量范数的批归一化。

    对每个特征通道的 3D 向量范数做标准 BatchNorm，然后将原始方向
    缩放至归一化后的范数。这保持了向量的方向信息（等变），
    仅约束了范数的分布。
    """
    def __init__(self, num_features, dim):
        super(VNBatchNorm, self).__init__()
        self.dim = dim
        if dim == 3 or dim == 4:
            self.bn = nn.BatchNorm1d(num_features)
        elif dim == 5:
            self.bn = nn.BatchNorm2d(num_features)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        '''
        norm = torch.norm(x, dim=2) + EPS
        norm_bn = self.bn(norm)
        norm = norm.unsqueeze(2)
        norm_bn = norm_bn.unsqueeze(2)
        x = x / norm * norm_bn

        return x


class VNLinearLeakyReLU(nn.Module):
    """
    组合 VNLinear + VNBatchNorm + VNLeakyReLU。

    先做等变线性映射，再做范数归一化，最后做方向感知非线性激活。
    """
    def __init__(self, in_channels, out_channels, dim=5, share_nonlinearity=False, negative_slope=0.2):
        super(VNLinearLeakyReLU, self).__init__()
        self.dim = dim
        self.negative_slope = negative_slope

        self.map_to_feat = nn.Linear(in_channels, out_channels, bias=False)
        self.batchnorm = VNBatchNorm(out_channels, dim=dim)

        if share_nonlinearity == True:
            self.map_to_dir = nn.Linear(in_channels, 1, bias=False)
        else:
            self.map_to_dir = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        '''
        # Linear
        p = self.map_to_feat(x.transpose(1,-1)).transpose(1,-1)
        # BatchNorm
        p = self.batchnorm(p)
        # LeakyReLU
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)
        dotprod = (p*d).sum(2, keepdims=True)
        mask = (dotprod >= 0).float()
        d_norm_sq = (d*d).sum(2, keepdims=True)
        x_out = self.negative_slope * p + (1-self.negative_slope) * (mask*p + (1-mask)*(p-(dotprod/(d_norm_sq+EPS))*d))
        return x_out


class VNLinearAndLeakyReLU(nn.Module):
    """
    等变 Linear + 可选 BatchNorm + LeakyReLU 的组合层。

    与 VNLinearLeakyReLU 的区别：
    - 使用 VNLinear 和 VNLeakyReLU 对象（而非内联实现）
    - 支持 use_batchnorm='norm' 或 'none'
    """
    def __init__(self, in_channels, out_channels, dim=5, share_nonlinearity=False, use_batchnorm='norm', negative_slope=0.2):
        super(VNLinearAndLeakyReLU, self).__init__()
        self.dim = dim
        self.share_nonlinearity = share_nonlinearity
        self.use_batchnorm = use_batchnorm
        self.negative_slope = negative_slope

        self.linear = VNLinear(in_channels, out_channels)
        self.leaky_relu = VNLeakyReLU(out_channels, share_nonlinearity=share_nonlinearity, negative_slope=negative_slope)

        self.use_batchnorm = use_batchnorm
        if use_batchnorm != 'none':
            self.batchnorm = VNBatchNorm(out_channels, dim=dim)

    def forward(self, x):
        '''
        x: point features of shape [B, in_channels, 3, npoint, ...]
        --------
        x_out: point features of shape [B, out_channels, 3, npoint, ...]
        '''
        # Conv
        x = self.linear(x)
        # InstanceNorm
        if self.use_batchnorm != 'none':
            x = self.batchnorm(x)
        # LeakyReLU
        x_out = self.leaky_relu(x)
        return x_out


class VNMaxPool(nn.Module):
    """
    方向感知的最大池化。

    通过学习一个方向向量 d，选择在该方向上投影最大的点作为池化结果。
    与普通 max-pool 选数值最大的不同，这里选的是"最符合某方向的向量"，
    从而保持 SO(3) 等变性。
    """
    def __init__(self, in_channels):
        super(VNMaxPool, self).__init__()
        self.map_to_dir = nn.Linear(in_channels, in_channels, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        --------
        x_max: 沿最后一维做方向感知 max pool
        '''
        d = self.map_to_dir(x.transpose(1,-1)).transpose(1,-1)
        dotprod = (x*d).sum(2, keepdims=True)
        idx = dotprod.max(dim=-1, keepdim=False)[1]
        index_tuple = torch.meshgrid([torch.arange(j) for j in x.size()[:-1]]) + (idx,)
        x_max = x[index_tuple]
        return x_max


class mean_pool(nn.Module):
    """
    普通平均池化。

    因为是线性操作（对各向量求和取平均），自然保持等变性。
    """
    def __init__(self):
        super(mean_pool, self).__init__()

    def forward(self, x, dim=-1, keepdim=False):
        return x.mean(dim=dim, keepdim=keepdim)


def mean_pool_func(x, dim=-1, keepdim=False):
    """平均池化的函数版本。"""
    return x.mean(dim=dim, keepdim=keepdim)


class VNStdFeatureLin(nn.Module):
    """
    单层线性投影的 VN 标准特征提取。

    通过一个可学习的线性层将等变特征投影到局部标架 z0 (3x3)，
    然后用 einsum 将原始特征旋转到该标架上，得到 SO(3) 不变的特征。

    normalize_frame=True 时，z0 的前两行被 Gram-Schmidt 正交化，
    第三行取叉积，使 z0 是标准正交矩阵（SO(3) 旋转矩阵）。
    """
    def __init__(self, in_channels, dim=4, normalize_frame=False):
        super(VNStdFeatureLin, self).__init__()
        self.dim = dim
        self.normalize_frame = normalize_frame
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels, 3, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        --------
        z0: [B, 3, 3, npoint, ...] — 学习到的局部标架
        x_std: [B, N_feat, 3, npoint, ...] — 投影后的不变特征
        '''
        z0 = x
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1)  # (B, 3, 3, npoint, nsample)

        if self.normalize_frame:
            # make z0 orthogonal. u2 = v2 - proj_u1(v2)
            v1 = z0[:,0,:]
            v1_norm = torch.sqrt((v1*v1).sum(1, keepdims=True))
            u1 = v1 / (v1_norm+EPS)
            v2 = z0[:,1,:]
            v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
            v2_norm = torch.sqrt((v2*v2).sum(1, keepdims=True))
            u2 = v2 / (v2_norm+EPS)

            # compute the cross product of the two output vectors
            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            z0 = z0.transpose(1, 2)

        if self.dim == 4:
            x_std = torch.einsum('bijm,bjkm->bikm', x, z0)
        elif self.dim == 3:
            x_std = torch.einsum('bij,bjk->bik', x, z0)
        elif self.dim == 5:
            x_std = torch.einsum('bijmn,bjkmn->bikmn', x, z0)

        return x_std, z0


class VNStdFeatureRe(nn.Module):
    """
    多层 VN 标准特征提取（带 ReLU 激活）。

    与 VNStdFeatureLin 的区别：在投影之前先经过两层 VN 降维
    （in_channels → in_channels/2 → in_channels/4），
    再线性投影到 2 或 3 维标架。
    """
    def __init__(self, in_channels, dim=4, normalize_frame=False, share_nonlinearity=False, negative_slope=0.2):
        super(VNStdFeatureRe, self).__init__()
        self.dim = dim
        self.normalize_frame = normalize_frame
        self.vn1 = VNLinearAndLeakyReLU(in_channels, in_channels//2, dim, share_nonlinearity, 'none', negative_slope)
        self.vn2 = VNLinearAndLeakyReLU(in_channels//2, in_channels//4, dim, share_nonlinearity, 'none', negative_slope)
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels//4, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels//4, 3, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        --------
        z0: [B, 3, 3, npoint, ...] — 学习到的局部标架
        x_std: [B, N_feat, 3, npoint, ...] — 投影后的不变特征
        '''
        z0 = x
        z0 = self.vn1(z0)
        z0 = self.vn2(z0)
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1)

        if self.normalize_frame:
            v1 = z0[:,0,:]
            v1_norm = torch.sqrt((v1*v1).sum(1, keepdims=True))
            u1 = v1 / (v1_norm+EPS)
            v2 = z0[:,1,:]
            v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
            v2_norm = torch.sqrt((v2*v2).sum(1, keepdims=True))
            u2 = v2 / (v2_norm+EPS)

            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            z0 = z0.transpose(1, 2)

        if self.dim == 4:
            x_std = torch.einsum('bijm,bjkm->bikm', x, z0)
        elif self.dim == 3:
            x_std = torch.einsum('bij,bjk->bik', x, z0)
        elif self.dim == 5:
            x_std = torch.einsum('bijmn,bjkmn->bikmn', x, z0)

        return x_std, z0


class VNStdFeature(nn.Module):
    """
    VN 标准特征提取（带 BatchNorm 版本）。

    与 VNStdFeatureRe 的区别：使用 VNLinearLeakyReLU（含 BN）
    而非 VNLinearAndLeakyReLU（可选 BN）。
    """
    def __init__(self, in_channels, dim=4, normalize_frame=False, share_nonlinearity=False, negative_slope=0.2):
        super(VNStdFeature, self).__init__()
        self.dim = dim
        self.normalize_frame = normalize_frame

        self.vn1 = VNLinearLeakyReLU(in_channels, in_channels//2, dim=dim, share_nonlinearity=share_nonlinearity, negative_slope=negative_slope)
        self.vn2 = VNLinearLeakyReLU(in_channels//2, in_channels//4, dim=dim, share_nonlinearity=share_nonlinearity, negative_slope=negative_slope)
        if normalize_frame:
            self.vn_lin = nn.Linear(in_channels//4, 2, bias=False)
        else:
            self.vn_lin = nn.Linear(in_channels//4, 3, bias=False)

    def forward(self, x):
        '''
        x: point features of shape [B, N_feat, 3, npoint, ...]
        --------
        z0: [B, 3, 3, npoint, ...] — 学习到的局部标架
        x_std: [B, N_feat, 3, npoint, ...] — 投影后的不变特征
        '''
        z0 = x
        z0 = self.vn1(z0)
        z0 = self.vn2(z0)
        z0 = self.vn_lin(z0.transpose(1, -1)).transpose(1, -1)

        if self.normalize_frame:
            v1 = z0[:,0,:]
            v1_norm = torch.sqrt((v1*v1).sum(1, keepdims=True))
            u1 = v1 / (v1_norm+EPS)
            v2 = z0[:,1,:]
            v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
            v2_norm = torch.sqrt((v2*v2).sum(1, keepdims=True))
            u2 = v2 / (v2_norm+EPS)

            u3 = torch.cross(u1, u2)
            z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
        else:
            z0 = z0.transpose(1, 2)

        if self.dim == 4:
            x_std = torch.einsum('bijm,bjkm->bikm', x, z0)
        elif self.dim == 3:
            x_std = torch.einsum('bij,bjk->bik', x, z0)
        elif self.dim == 5:
            x_std = torch.einsum('bijmn,bjkmn->bikmn', x, z0)

        return x_std, z0


def norm_frame(z0):
    """
    将前两个向量正交化为标准正交标架。

    对 z0 的前两个向量做 Gram-Schmidt 正交化，第三轴取叉积。
    输入/输出均视为 (B, 3, 3, ...) 的标架张量。
    """
    v1 = z0[:,0,:]
    v1_norm = torch.sqrt((v1*v1).sum(1, keepdims=True))
    u1 = v1 / (v1_norm+EPS)
    v2 = z0[:,1,:]
    v2 = v2 - (v2*u1).sum(1, keepdims=True)*u1
    v2_norm = torch.sqrt((v2*v2).sum(1, keepdims=True))
    u2 = v2 / (v2_norm+EPS)

    u3 = torch.cross(u1, u2)
    z0 = torch.stack([u1, u2, u3], dim=1).transpose(1, 2)
    return z0
