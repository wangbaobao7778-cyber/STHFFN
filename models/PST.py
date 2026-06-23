import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import math

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class DividedSpaceTimeAttentionBlock(nn.Module):

    def __init__(self, dim, num_heads, num_frames, num_patches, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.num_frames = num_frames
        self.num_patches = num_patches

        # --- Temporal Attention ---
        self.norm1 = nn.LayerNorm(dim)
        self.temporal_attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)

        # --- Spatial Attention ---
        self.norm2 = nn.LayerNorm(dim)
        self.spatial_attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)

        # --- MLP ---
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        # x: [B, T*N, D]
        B, Total, D = x.shape
        T = self.num_frames
        N = self.num_patches

        # === 1. Temporal Attention ===
        # Target: [B*N, T, D]

        # Residual
        residual = x

        x = self.norm1(x)

        x = x.view(B, T, N, D)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B * N, T, D)

        x, _ = self.temporal_attn(x, x, x)

        # Restore shape
        x = x.view(B, N, T, D)
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(B, T * N, D)

        # Residual connection
        x = x + residual

        # === 2. Spatial Attention ===
        # Target: [B*T, N, D]

        residual = x
        x = self.norm2(x)

        x = x.view(B, T, N, D)
        x = x.reshape(B * T, N, D)

        x, _ = self.spatial_attn(x, x, x)

        # Restore shape
        x = x.view(B, T, N, D)
        x = x.reshape(B, T * N, D)

        # Residual connection
        x = x + residual

        # === 3. MLP ===
        x = x + self.mlp(self.norm3(x))

        return x

class PSTBlock(nn.Module):
    def __init__(self, dim, num_heads, num_frames, num_patches, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.num_frames = num_frames
        self.num_patches = num_patches

        # --- Branch 1: Left ---
        self.norm_s1 = nn.LayerNorm(dim)
        self.sa_1 = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        
        self.norm_t1 = nn.LayerNorm(dim)
        self.ta_1 = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)

        # --- Branch 2: Right ---
        self.norm_t2 = nn.LayerNorm(dim)
        self.ta_2 = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        
        self.norm_s2 = nn.LayerNorm(dim)
        self.sa_2 = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)

        # --- MLP ---
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        # x: [B, T*N, D]
        B, Total, D = x.shape
        T = self.num_frames
        N = self.num_patches

        # Reshape to [B, T, N, D]
        x_reshaped = x.view(B, T, N, D)

        # ==========================================
        # Branch 1 (Left): SA -> TA
        # ==========================================
        # 1. Spatial Attention
        # Target: [B*T, N, D]
        x_s1 = x_reshaped.reshape(B * T, N, D)
        norm_x_s1 = self.norm_s1(x_s1)
        sa1_out, _ = self.sa_1(norm_x_s1, norm_x_s1, norm_x_s1)
        
        # Equation (1): with residual
        f_space = x_s1 + sa1_out
        f_space = f_space.view(B, T, N, D)

        # 2. Temporal Attention
        # Target: [B*N, T, D]
        x_t1 = f_space.permute(0, 2, 1, 3).reshape(B * N, T, D)
        norm_x_t1 = self.norm_t1(x_t1)
        ta1_out, _ = self.ta_1(norm_x_t1, norm_x_t1, norm_x_t1)
        
        # Equation (2): no residual after TA
        # Restore to [B, T, N, D]
        f_left = ta1_out.view(B, N, T, D).permute(0, 2, 1, 3) 

        # ==========================================
        # Branch 2 (Right): TA -> SA
        # ==========================================
        # 1. Temporal Attention
        x_t2 = x_reshaped.permute(0, 2, 1, 3).reshape(B * N, T, D)
        norm_x_t2 = self.norm_t2(x_t2)
        ta2_out, _ = self.ta_2(norm_x_t2, norm_x_t2, norm_x_t2)
        
        # Equation (3): with residual
        f_time = x_t2 + ta2_out
        f_time = f_time.view(B, N, T, D).permute(0, 2, 1, 3)

        # 2. Spatial Attention
        x_s2 = f_time.reshape(B * T, N, D)
        norm_x_s2 = self.norm_s2(x_s2)
        sa2_out, _ = self.sa_2(norm_x_s2, norm_x_s2, norm_x_s2)
        
        # Equation (4): no residual after SA
        f_right = sa2_out.view(B, T, N, D)

        # ==========================================
        # Fusion: Merge branches
        # ==========================================
        # Add and restore to [B, T*N, D]
        out = (f_left + f_right).reshape(B, T * N, D)

        out = out + self.mlp(self.norm_mlp(out))

        return out
    

class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.proj = nn.Linear(dim, dim)

    def forward(self, x_original, x_cross):
        # x_original
        # x_cross
        
        # Gate coefficient z (0~1)
        z = self.gate_net(torch.cat([x_original, x_cross], dim=-1))

        # Fusion: z * original + (1-z) * cross
        out = z * x_original + (1 - z) * self.proj(x_cross)
        return out


class BIE(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        # Branch 1 (HBO2) Cross Attention: Q=X1, K=X2, V=X2
        self.cross_attn_1 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)

        # Branch 2 (HBR) Cross Attention: Q=X2, K=X1, V=X1
        self.cross_attn_2 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, dropout=dropout)

        self.gate_1 = GatedFusion(dim)
        self.gate_2 = GatedFusion(dim)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x1, x2):
        # 1. Cross Attention
        # Branch 1 update: Q from X1, K/V from X2
        x1_norm = self.norm1(x1)
        x2_norm = self.norm2(x2)

        attn_out_1, _ = self.cross_attn_1(query=x1_norm, key=x2_norm, value=x2_norm)

        # Branch 2 update: Q from X2, K/V from X1
        attn_out_2, _ = self.cross_attn_2(query=x2_norm, key=x1_norm, value=x1_norm)

        # 2. Gating & Update
        out1 = self.gate_1(x1, attn_out_1)
        out2 = self.gate_2(x2, attn_out_2)

        return out1, out2

class BIE_Concat(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.fusion = nn.Linear(dim * 2, dim)

        self.gate_1 = GatedFusion(dim)
        self.gate_2 = GatedFusion(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x1, x2):
        x1_norm = self.norm1(x1)
        x2_norm = self.norm2(x2)

        merged = self.fusion(torch.cat([x1_norm, x2_norm], dim=-1))

        out1 = self.gate_1(x1, merged)
        out2 = self.gate_2(x2, merged)

        return out1, out2