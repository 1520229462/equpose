"""
EquiPose V2: 基于 Point Transformer 深层标量调制的 SE(3)-等变 3D 人体姿态估计.

4 阶段架构:
  1. 深层等变向量基 (VTR encoder) → V_local, V_global
  2. 不变 Gram 矩阵融合 + pt_proj → S_input (旋转不变标量)
  3. 不变 Point Transformer 骨干 → 全局池化 → 三组 MLP → W_q1, W_q2, W_k
  4. 动态投影核 (DPK): Q_i = W_qi·V_global → 多查询注意力 → Y_attn + VN 残差 + centroid

所有操作保持严格 SE(3) 等变性: f(R·X + t) = R·f(X) + t.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from equpose.nn import geometry
from equpose.nn import blocks
from equpose.nn import vn
from equpose.nn import graph


# ==============================================================================
# 阶段 1: 深层等变向量基
# ==============================================================================

class DeepEquivariantEncoder(nn.Module):
    """
    复现 VTR_encoder 架构, 同时输出 V_local 和 V_global.

    V_local:  逐点等变特征, 用于 Gram 矩阵计算.
    V_global: 池化 + 精炼后的全局等变特征, 用于调制输出.

    输入:  (B, N, 3)  中心化点云
    输出:  V_local  (B, 1024, 3, N)
           V_global (B, v_global_dim, 3)
    """
    def __init__(self, hypers_encoder, v_global_dim=256):
        super().__init__()

        # 4 层级联 KNN 分组器 (与 VTR_encoder 相同)
        self.grouper_l1 = geometry.get_local_area_new(hypers_encoder.group_1)
        self.grouper_l2 = geometry.get_local_area_new(hypers_encoder.group_2)
        self.grouper_l3 = geometry.get_local_area_new(hypers_encoder.group_3)
        self.grouper_l4 = geometry.get_local_area_new(hypers_encoder.group_4)

        self.vn_1 = blocks.vnn_block(hypers_encoder.vn_1)
        self.vn_2 = blocks.vnn_block(hypers_encoder.vn_2)
        self.vn_3 = blocks.vnn_block(hypers_encoder.vn_3)
        self.vn_4 = blocks.vnn_block(hypers_encoder.vn_4)

        self.pool1 = vn.mean_pool()
        self.pool2 = vn.mean_pool()
        self.pool3 = vn.mean_pool()
        self.pool4 = vn.mean_pool()

        self.vn_5 = blocks.vnn_block(hypers_encoder.vn_5)
        vn_channels = hypers_encoder.vn_5['layers'][-1]  # 1024

        self.gl_maxpool = vn.VNMaxPool(vn_channels)
        self.gl_meanpool = vn.mean_pool()

        # V_global 精炼: 1024 -> 512 -> v_global_dim
        self.vn_global_1 = vn.VNLinearAndLeakyReLU(
            1024, 512, dim=3, use_batchnorm='none', negative_slope=0.2
        )
        self.vn_global_2 = vn.VNLinear(512, v_global_dim)

        self.v_global_dim = v_global_dim

    def forward(self, points_xyz):
        """
        points_xyz: (B, N, 3) 中心化点云
        """
        points_fts = points_xyz.permute(0, 2, 1).contiguous().unsqueeze(1)

        group_xyz_1, group_fts_1, _, _ = self.grouper_l1(points_xyz, points_fts)
        group_fts_1 = self.vn_1(group_fts_1)
        mean_fts_1 = self.pool1(group_fts_1)

        group_xyz_2, group_fts_2, _, _ = self.grouper_l2(points_xyz, mean_fts_1)
        group_fts_2 = self.vn_2(group_fts_2)
        mean_fts_2 = self.pool2(group_fts_2)

        group_xyz_3, group_fts_3, _, _ = self.grouper_l3(points_xyz, mean_fts_2)
        group_fts_3 = self.vn_3(group_fts_3)
        mean_fts_3 = self.pool3(group_fts_3)

        group_xyz_4, group_fts_4, _, _ = self.grouper_l4(points_xyz, mean_fts_3)
        group_fts_4 = self.vn_4(group_fts_4)
        mean_fts_4 = self.pool4(group_fts_4)

        cat_fts = torch.cat((mean_fts_1, mean_fts_2, mean_fts_3, mean_fts_4), dim=1)
        V_local = self.vn_5(cat_fts)  # (B, 1024, 3, N)

        cat_fts_max = self.gl_maxpool(V_local)    # (B, 1024, 3)
        cat_fts_mean = self.gl_meanpool(V_local)  # (B, 1024, 3)
        gl_fts = torch.cat([cat_fts_max, cat_fts_mean], dim=1)  # (B, 2048, 3)

        V_global = self.vn_global_2(self.vn_global_1(gl_fts))  # (B, v_global_dim, 3)

        return V_local, V_global


# ==============================================================================
# 阶段 2: 不变 Gram 矩阵融合
# ==============================================================================

class GramInvariantExtractor(nn.Module):
    """
    将等变 VN 特征转换为旋转不变的标量特征.

    对 V_proj (B, D, 3, N), Gram 矩阵 G[b,d,k,i] = sum_v V_proj[b,d,v,i] * V_proj[b,k,v,i]
    严格旋转不变, 因为: (R·V)^T · (R·V) = V^T · R^T · R · V = V^T · V.

    输入:  V_local (B, 1024, 3, N), scalar_features (B, S, N)
    输出:  (B, out_channels, N) — Gram + 标量特征融合后的不变特征
    """
    def __init__(self, in_channels=1024, proj_dim=16, out_channels=256, scalar_feat_dim=2):
        super().__init__()
        self.proj_dim = proj_dim
        self.out_channels = out_channels
        self.vn_proj = vn.VNLinear(in_channels, proj_dim)

        # 将 Gram 特征 (D*D 维) 与标量特征 (scalar_feat_dim 维) 融合投影
        gram_dim = proj_dim * proj_dim
        self.pt_proj = nn.Sequential(
            nn.Conv1d(gram_dim + scalar_feat_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, V_local, scalar_features):
        """
        V_local:         (B, 1024, 3, N)
        scalar_features:  (B, S, N)
        """
        V_proj = self.vn_proj(V_local)  # (B, proj_dim, 3, N)

        # 可以改成点间Gram矩阵 B，N，N
        # 通道间 Gram 矩阵: 旋转不变
        G = torch.einsum('bdvi,bkvi->bdki', V_proj, V_proj)  # (B, proj_dim, proj_dim, N)

        B, D, _, N = G.shape
        G_flat = G.reshape(B, D * D, N)  # (B, D*D, N)

        S_cat = torch.cat([G_flat, scalar_features], dim=1)  # (B, D*D+S, N)
        S_fused = self.pt_proj(S_cat)  # (B, out_channels, N)
        return S_fused


# ==============================================================================
# 阶段 3: 不变 Point Transformer 骨干
# ==============================================================================

class InvariantPointTransformerBlock(nn.Module):
    """
    在不变标量特征上操作的单层 Point Transformer 块.

    等变性保证: RPE 仅使用 L2 距离 ||p_i - p_j||, 不使用相对位置向量 (p_i - p_j).
    在旋转 R 下:
        ||R·p_i - R·p_j|| = ||p_i - p_j||
    因此 RPE 严格旋转不变. 结合输入的不变标量, 整个块的输出保持旋转不变.

    架构 (pre-norm):
        x = x + Attn(LN(x), xyz)
        x = x + FFN(LN(x))
    """
    def __init__(self, dim, num_neighbors=16, num_heads=4, mlp_ratio=4.0, rpe_hidden=64):
        super().__init__()
        self.dim = dim
        self.num_neighbors = num_neighbors
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, f"dim {dim} 必须能被 num_heads {num_heads} 整除"

        # Q, K, V, 输出投影 (标准 Linear, 特征是不变标量)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        # RPE: 将标量 L2 距离映射为每头注意力偏置
        # 关键: 仅使用 d_ij = ||p_i - p_j||, 不使用 p_i - p_j
        self.rpe_mlp = nn.Sequential(
            nn.Linear(1, rpe_hidden),
            nn.ReLU(),
            nn.Linear(rpe_hidden, num_heads),
        )

        # 前馈网络
        hidden_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x, xyz):
        """
        x:   (B, C, N)  不变标量特征
        xyz: (B, N, 3)  点坐标 (仅用于计算 L2 距离)

        返回: (B, C, N)
        """
        B, C, N = x.shape
        K = min(self.num_neighbors, N)
        H = self.num_heads
        D = self.head_dim

        # --- Pre-norm 并转置为 (B, N, C) ---
        x_t = x.permute(0, 2, 1)  # (B, N, C)
        x_normed = self.norm1(x_t)

        # --- 在 xyz 坐标上做 KNN ---
        xyz_knn = xyz.permute(0, 2, 1).contiguous()  # (B, 3, N)
        knn_idx = graph.knn(xyz_knn, K)  # (B, N, K)

        # --- 收集邻居 xyz 用于距离计算 ---
        idx_base = torch.arange(0, B, device=x.device).view(-1, 1, 1) * N
        knn_idx_flat = (knn_idx + idx_base).view(-1)
        xyz_flat = xyz.reshape(B * N, 3)
        neighbor_xyz = xyz_flat[knn_idx_flat].view(B, N, K, 3)  # (B, N, K, 3)
        center_xyz = xyz.unsqueeze(2)  # (B, N, 1, 3)

        # L2 距离 (不使用相对位置向量!)
        d_ij = torch.norm(neighbor_xyz - center_xyz, dim=-1, keepdim=True)  # (B, N, K, 1)
        rpe = self.rpe_mlp(d_ij)  # (B, N, K, H)

        # --- 收集邻居标量特征用于计算 K, V ---
        x_flat = x_normed.reshape(B * N, C)
        neighbor_feats = x_flat[knn_idx_flat].view(B, N, K, C)  # (B, N, K, C)

        # --- 多头投影 ---
        Q = self.q_proj(x_normed).view(B, N, H, D)                # (B, N, H, D)
        K_proj = self.k_proj(neighbor_feats).view(B, N, K, H, D)  # (B, N, K, H, D)
        V_proj = self.v_proj(neighbor_feats).view(B, N, K, H, D)  # (B, N, K, H, D)

        # --- 缩放点积注意力 + 距离 RPE ---
        attn = torch.einsum('bnhd,bnkhd->bnkh', Q, K_proj) / np.sqrt(float(D))  # (B, N, K, H)
        attn = attn + rpe
        attn = F.softmax(attn, dim=2)

        # --- 加权聚合 ---
        out = torch.einsum('bnkh,bnkhd->bnhd', attn, V_proj)  # (B, N, H, D)
        out = out.reshape(B, N, C)
        out = self.out_proj(out)

        # --- 残差连接 ---
        x_t = x_t + out

        # --- Pre-norm FFN ---
        x_t = x_t + self.ffn(self.norm2(x_t))

        x = x_t.permute(0, 2, 1)  # (B, C, N)
        return x


# ==============================================================================
# 标量特征处理器
# ==============================================================================

class ScalarFeatureProcessor(nn.Module):
    """
    将中心化坐标 + 可选额外标量通道处理为旋转不变标量特征.

    1. 计算 dist, log(1+dist) 作为基础旋转不变特征 (2 通道)
    2. 若 extra_feats 存在, 通过小型 MLP 扩展其维度
    3. 拼接后通过 Conv1d+BN+GELU 投影到统一 out_channels

    输入:  xyz_centered (B, N, 3), extra_feats (B, N, E) or None
    输出:  (B, out_channels, N)
    """
    def __init__(self, extra_feat_dim=0, mlp_hidden=64, out_channels=64):
        super().__init__()
        self.extra_feat_dim = extra_feat_dim
        self.out_channels = out_channels

        if extra_feat_dim > 0:
            self.extra_mlp = nn.Sequential(
                nn.Linear(extra_feat_dim, mlp_hidden),
                nn.ReLU(),
                nn.Linear(mlp_hidden, mlp_hidden),
                nn.ReLU(),
            )
            proj_in = 2 + mlp_hidden
        else:
            proj_in = 2

        self.proj = nn.Sequential(
            nn.Conv1d(proj_in, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, xyz_centered, extra_feats=None):
        dist = torch.norm(xyz_centered, dim=-1, keepdim=True)  # (B, N, 1)
        log_dist = torch.log(1.0 + dist)
        scalar = torch.cat([dist, log_dist], dim=-1)  # (B, N, 2)

        if extra_feats is not None and self.extra_feat_dim > 0:
            extra = self.extra_mlp(extra_feats)  # (B, N, mlp_hidden)
            scalar = torch.cat([scalar, extra], dim=-1)

        scalar = scalar.permute(0, 2, 1)  # (B, C, N)
        return self.proj(scalar)  # (B, out_channels, N)


# ==============================================================================
# EquiPose V2: 完整模型
# ==============================================================================

class EquiPoseV2(nn.Module):
    """
    EquiPose V2: 基于 Point Transformer 深层标量调制的 SE(3)-等变 3D 姿态估计.

    管线:
        1. VTR encoder → V_local (B, 1024, 3, N), V_global (B, v_global_dim, 3)
        2. Gram 矩阵 + 标量特征 → S_input (B, gram_out_dim, N)
        3. Point Transformer (L2-RPE) → 全局池化 → 三组 MLP → W_q1, W_q2, W_k
        4. 动态投影核: Q_i = W_qi · V_global → 多查询注意力 → Y_attn
        5. VN 残差: V_global → VNLinear → F_res
        6. Y = Y_attn + F_res + centroid

    参数:
        encoder_hypers:     hyper_encoder.vtr_encoder 配置
        num_joints:         输出关键点数量 (默认 17, COCO 骨架)
        v_global_dim:       V_global 通道维度 (默认 128)
        pt_dim:             Point Transformer 特征维度 (默认 256)
        pt_layers:          Transformer 块层数 (默认 4)
        pt_heads:           注意力头数 (默认 4)
        pt_neighbors:       KNN 近邻数 (默认 16)
        extra_scalar_channels: 额外旋转不变标量通道数 (默认 0)
    """
    def __init__(self, encoder_hypers, num_joints=17,
                 v_global_dim=128, pt_dim=256, pt_layers=4,
                 pt_heads=4, pt_neighbors=16, extra_scalar_channels=0):
        super().__init__()

        # 阶段 1: 等变编码器
        self.encoder = DeepEquivariantEncoder(encoder_hypers, v_global_dim=v_global_dim)

        # 阶段 2: 标量特征处理器 (dist/log_dist + extra MLP → proj)
        self.scalar_processor = ScalarFeatureProcessor(
            extra_feat_dim=extra_scalar_channels, mlp_hidden=64, out_channels=64,
        )

        # 阶段 2: Gram 不变提取器 (Gram + 标量 → 融合投影)
        gram_out_dim = 256
        self.gram_extractor = GramInvariantExtractor(
            in_channels=512, proj_dim=16,
            out_channels=gram_out_dim, scalar_feat_dim=self.scalar_processor.out_channels,
        )

        # 阶段 3: 输入嵌入 (gram_out_dim → pt_dim)
        self.pt_embed = nn.Sequential(
            nn.Conv1d(gram_out_dim, pt_dim, 1),
            nn.ReLU(),
            nn.Conv1d(pt_dim, pt_dim, 1),
        )

        # 阶段 3: 堆叠 Point Transformer 块
        self.pt_blocks = nn.ModuleList([
            InvariantPointTransformerBlock(
                dim=pt_dim,
                num_neighbors=pt_neighbors,
                num_heads=pt_heads,
                mlp_ratio=4.0,
            )
            for _ in range(pt_layers)
        ])

        # 阶段 3: 全局池化 → 共享骨干 + 三组轻量投影头 (Q1, Q2, K)
        pool_dim = pt_dim * 2  # max + mean 拼接
        mlp_out_dim = num_joints * v_global_dim

        self.mlp_shared = nn.Sequential(
            nn.Linear(pool_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
        )
        self.mlp_head_q1 = nn.Linear(512, mlp_out_dim)
        self.mlp_head_q2 = nn.Linear(512, mlp_out_dim)
        self.mlp_head_k  = nn.Linear(512, mlp_out_dim)

        # 阶段 4: VN 残差路径 (轻量等变 FFN)
        self.vn_residual = nn.Sequential(
            vn.VNLinearAndLeakyReLU(v_global_dim, 128, dim=3,
                                           use_batchnorm='none', negative_slope=0.2),
            vn.VNLinear(128, num_joints),
        )

        self.num_joints = num_joints
        self.v_global_dim = v_global_dim

    def forward(self, points_xyz, extra_feats=None):
        """
        points_xyz: (B, N, 3)   输入的雷达点云坐标
        extra_feats: (B, N, E)  可选的旋转不变标量通道 (速度、强度等)

        返回:
          pred_joints: (B, num_joints, 3)  预测的 3D 关键点
        """
        B, N, _ = points_xyz.shape

        # 平移处理: 中心化 → 等变变换 → 恢复平移
        centroid = points_xyz.mean(dim=1, keepdim=True)  # (B, 1, 3)
        xyz_centered = points_xyz - centroid

        # ---- 阶段 1: 深层等变向量基 ----
        V_local, V_global = self.encoder(xyz_centered)
        # V_local:  (B, 1024, 3, N)
        # V_global: (B, v_global_dim, 3)

        # ---- 阶段 2: 不变 Gram 矩阵融合 ----
        scalar_features = self.scalar_processor(xyz_centered, extra_feats)  # (B, out_channels, N)
        S_input = self.gram_extractor(V_local, scalar_features)  # (B, gram_out_dim, N)

        # ---- 阶段 3: 不变 Point Transformer ----
        S_deep = self.pt_embed(S_input)  # (B, pt_dim, N)
        for pt_block in self.pt_blocks:
            S_deep = pt_block(S_deep, xyz_centered)  # (B, pt_dim, N)

        # 沿点维度全局池化
        S_max = F.adaptive_max_pool1d(S_deep, 1).squeeze(-1)   # (B, pt_dim)
        S_mean = S_deep.mean(dim=-1)                             # (B, pt_dim)
        S_global = torch.cat([S_max, S_mean], dim=-1)            # (B, 2*pt_dim)

        # ---- 阶段 4: 不变权重生成 + 动态投影核 + VN 残差 ----
        # Step 1: 共享骨干 + 轻量投影头生成三组动态投影权重
        feat = self.mlp_shared(S_global)
        W_q1 = self.mlp_head_q1(feat).reshape(B, self.num_joints, self.v_global_dim)
        W_q2 = self.mlp_head_q2(feat).reshape(B, self.num_joints, self.v_global_dim)
        W_k  = self.mlp_head_k(feat).reshape(B, self.num_joints, self.v_global_dim)

        # Step 2: 动态投影 — 标量权重 × 等变向量 = 等变 Q/K
        Q1 = torch.einsum('bjc,bcx->bjx', W_q1, V_global)  # (B, num_joints, 3)
        Q2 = torch.einsum('bjc,bcx->bjx', W_q2, V_global)  # (B, num_joints, 3)
        K  = torch.einsum('bjc,bcx->bjx', W_k,  V_global)  # (B, num_joints, 3)

        # Step 3: 多查询注意力 — 向量内积 → 不变分数 → 软加权
        s1 = torch.sum(Q1 * K, dim=-1, keepdim=True)  # (B, num_joints, 1)
        s2 = torch.sum(Q2 * K, dim=-1, keepdim=True)  # (B, num_joints, 1)
        alpha = F.softmax(torch.cat([s1, s2], dim=-1), dim=-1)  # (B, num_joints, 2)
        Y_attn = Q1 * alpha[..., 0:1] + Q2 * alpha[..., 1:2]  # (B, num_joints, 3)

        # Step 4: VN 等变残差
        F_res = self.vn_residual(V_global)  # (B, num_joints, 3)

        # Step 5: 融合输出
        Y_rel = Y_attn + F_res  # (B, num_joints, 3)

        return Y_rel
