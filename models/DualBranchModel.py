import torch
import torch.nn as nn
import torch.nn.functional as F
from .TemporalFusionModule import TemporalFusionModule
# 1. 这里的导入改成了 PSTBlock
from .PST import PSTBlock, BIE, BIE_Concat
from .Embed import CustomPatchEmbedding, VideoPatchEmbeddingWrapper


class LayerNorm1d(nn.Module):
    r"""
    支持 (B, C, L) 格式的 LayerNorm
    """
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None] * x + self.bias[:, None]
        return x


class CrossConvolutionalModulation1D(nn.Module):
    def __init__(self, dim, kernel_size=11):
        super().__init__()
        self.norm_q = LayerNorm1d(dim)
        self.norm_ctx = LayerNorm1d(dim)
        self.att = nn.Sequential(
            nn.Conv1d(dim, dim, 1),
            nn.GELU(),
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        )
        self.v = nn.Conv1d(dim, dim, 1)
        self.proj = nn.Conv1d(dim, dim, 1)

    def forward(self, x, context):
        x_norm = self.norm_q(x)
        ctx_norm = self.norm_ctx(context)
        a = self.att(x_norm)
        v = self.v(ctx_norm)
        z = a * v
        return self.proj(z)


class DualBranchRecurrentModel(nn.Module):
    def __init__(self,
                 embed_dim=64,
                 num_heads=4,
                 depth=3,
                 k_memory=20,
                 num_classes=2,
                 chunk_size=10, drop=0., attn_drop=0., roi_mode='original'):
        super().__init__()

        self.depth = depth
        self.chunk_size = chunk_size
        self.embed_dim = embed_dim

        # 1. Embedding Layers
        self.patch_embed_hbo = CustomPatchEmbedding(in_channels=1, embed_dim=embed_dim, roi_mode=roi_mode)
        num_patches = self.patch_embed_hbo.num_patches
        self.video_wrapper_hbo = VideoPatchEmbeddingWrapper(
            patch_embed_module=self.patch_embed_hbo,
            num_frames=chunk_size,
            embed_dim=embed_dim
        )

        self.patch_embed_hbr = CustomPatchEmbedding(in_channels=1, embed_dim=embed_dim, roi_mode=roi_mode)
        self.video_wrapper_hbr = VideoPatchEmbeddingWrapper(
            patch_embed_module=self.patch_embed_hbr,
            num_frames=chunk_size,
            embed_dim=embed_dim
        )

        # 2.
        self.hbo2_blocks = nn.ModuleList([
            PSTBlock(embed_dim, num_heads, chunk_size, num_patches, drop=drop, attn_drop=attn_drop) for _ in range(depth)
        ])
        self.hbr_blocks = nn.ModuleList([
            PSTBlock(embed_dim, num_heads, chunk_size, num_patches, drop=drop, attn_drop=attn_drop) for _ in range(depth)
        ])
        self.bie_layers = nn.ModuleList([
            BIE(embed_dim, num_heads) for _ in range(depth)
        ])

        # 3. Fusion Modules & Classifier
        self.fusion_hbo2 = TemporalFusionModule(embed_dim, k_memory)
        self.fusion_hbr = TemporalFusionModule(embed_dim, k_memory)
        self.cross_mod = CrossConvolutionalModulation1D(dim=embed_dim, kernel_size=11)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, num_classes)
        )

    def forward_one_step(self, hbo2_emb, hbr_emb):
        x1 = hbo2_emb
        x2 = hbr_emb
        B, T, N, D = x1.shape

        x1 = x1.view(B, T * N, D)
        x2 = x2.view(B, T * N, D)

        for i in range(self.depth):
            x1 = self.hbo2_blocks[i](x1)
            x2 = self.hbr_blocks[i](x2)
            x1, x2 = self.bie_layers[i](x1, x2)

        f_t_hbo2 = self.fusion_hbo2(x1)
        f_t_hbr = self.fusion_hbr(x2)

        return f_t_hbo2, f_t_hbr

    def forward(self, hbo2_raw, hbr_raw):
        if hbo2_raw.dim() == 4:
            hbo2_raw = hbo2_raw.unsqueeze(2)
            hbr_raw = hbr_raw.unsqueeze(2)

        batch_size, time_steps, _, _, _ = hbo2_raw.shape

        self.fusion_hbo2.reset_memory()
        self.fusion_hbr.reset_memory()

        final_hbo2 = None
        final_hbr = None
        step = self.chunk_size


        for t in range(0, time_steps, step):
            if t + step > time_steps:
                break

            chunk_hbo2 = hbo2_raw[:, t: t + step, ...]
            chunk_hbr = hbr_raw[:, t: t + step, ...]

            emb_hbo2 = self.video_wrapper_hbo(chunk_hbo2)
            emb_hbr = self.video_wrapper_hbr(chunk_hbr)

            out_hbo2, out_hbr = self.forward_one_step(emb_hbo2, emb_hbr)

            if t == time_steps - step:
                final_hbo2 = out_hbo2
                final_hbr = out_hbr


        feat_hbo2 = final_hbo2.transpose(1, 2)
        feat_hbr = final_hbr.transpose(1, 2)

        fused_feat = self.cross_mod(feat_hbo2, feat_hbr)

        fused_feat = fused_feat.mean(dim=-1)

        logits = self.classifier(fused_feat)

        return logits