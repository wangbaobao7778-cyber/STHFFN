import torch
import torch.nn as nn
from typing import Tuple


class CustomPatchEmbedding(nn.Module):
    def __init__(self, in_channels: int = 1, embed_dim: int = 64, roi_mode: str = 'original'):
        super().__init__()
        self.embed_dim = embed_dim
        self.roi_mode = roi_mode

        # (h, w, y_start, x_start)
        if roi_mode == 'original':
            self.patch_definitions = [
                (2, 3, 0, 0), (1, 3, 0, 3), (2, 3, 0, 6),
                (3, 3, 2, 0), (4, 3, 1, 3), (3, 3, 2, 6)
            ]
        elif roi_mode == 'full':
            self.patch_definitions = [
                (5, 9, 0, 0)
            ]
        elif roi_mode == 'hemi_4_5':
            self.patch_definitions = [
                (5, 4, 0, 0), 
                (5, 5, 0, 4)  
            ]
        elif roi_mode == 'hemi_5_4':
            self.patch_definitions = [
                (5, 5, 0, 0), 
                (5, 4, 0, 5)  
            ]
        elif roi_mode == 'three_columns':
            self.patch_definitions = [
                (5, 3, 0, 0), 
                (5, 3, 0, 3), 
                (5, 3, 0, 6)  
            ]
        else:
            raise ValueError(f"Unknown roi_mode: {roi_mode}")

        self.num_patches = len(self.patch_definitions)

        self.patch_projs = nn.ModuleList()
        for h, w, _, _ in self.patch_definitions:
            self.patch_projs.append(nn.Conv2d(in_channels, embed_dim, kernel_size=(h, w)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B * T, C, H, W]
        patch_embeddings = []
        for i, (h, w, y_start, x_start) in enumerate(self.patch_definitions):
            # image-patch: [B * T, C, H, W] -> [B * T, C, h, w]
            image_patch = x[..., y_start: y_start + h, x_start: x_start + w]
            
            # [B * T, C, h, w] -> [B * T, D, 1, 1]
            patch_proj_output = self.patch_projs[i](image_patch)
            
            # Flatten: [B, D, 1, 1] -> [B, D] -> [B, 1, D]
            flattened_patch = patch_proj_output.flatten(2).transpose(1, 2)
            patch_embeddings.append(flattened_patch)

        # [B, num_patches, D]
        return torch.cat(patch_embeddings, dim=1)


class VideoPatchEmbeddingWrapper(nn.Module):
    def __init__(self, patch_embed_module, num_frames, embed_dim):
        super().__init__()
        self.patch_embed = patch_embed_module
        self.num_frames = num_frames
        self.embed_dim = embed_dim

        # --- Time Embeddings ---
        # [1, T, 1, D] -> [B, T, N, D]
        self.time_embed = nn.Parameter(torch.zeros(1, num_frames, 1, embed_dim))

        nn.init.trunc_normal_(self.time_embed, std=0.02)

    def forward(self, x):
        """
        Input x: [Batch_Size, T, C, H, W]
        Output out: [Batch_Size, T * N, Embed_Dim]
        """
        B, T, C, H, W = x.shape

        # 1. Merge Batch and Time
        # [B, T, C, H, W] -> [B * T, C, H, W]
        x_merged = x.reshape(B * T, C, H, W)

        # 2. Process with CustomPatchEmbedding
        # [B * T, Num_Patches, Embed_Dim]
        spatial_tokens = self.patch_embed(x_merged)

        N = spatial_tokens.shape[1]

        # 3. Split Batch and Time
        # [B * T, N, D] -> [B, T, N, D]
        video_tokens = spatial_tokens.view(B, T, N, self.embed_dim)

        # 4. Add Time Embeddings
        # video_tokens: [B, T, N, D] + time_embed: [1, T, 1, D]
        video_tokens = video_tokens + self.time_embed

        return video_tokens


if __name__ == '__main__':
    BATCH_SIZE = 2
    FRAMES = 8
    CHANNELS = 1
    HEIGHT = 5
    WIDTH = 9
    EMBED_DIM = 128

    base_embed = CustomPatchEmbedding(in_channels=CHANNELS, embed_dim=EMBED_DIM)
    
    video_adapter = VideoPatchEmbeddingWrapper(
        patch_embed_module=base_embed,
        num_frames=FRAMES,
        embed_dim=EMBED_DIM
    )

    input_video = torch.randn(BATCH_SIZE, FRAMES, CHANNELS, HEIGHT, WIDTH)
    print(f"Input Video Shape: {input_video.shape}")

    final_tokens = video_adapter(input_video)
    print(final_tokens.shape)
    
    # Expected Tokens = 48
    expected_seq_len = FRAMES * base_embed.num_patches

    print(f"TimeSformer Input Shape: {final_tokens.shape}")
    print(f"Expected Shape: [{BATCH_SIZE}, {expected_seq_len}, {EMBED_DIM}]")

    if final_tokens.shape == (BATCH_SIZE, expected_seq_len, EMBED_DIM):
        print("✅ Shape validation passed!")
    else:
        print("❌ Shape mismatch, please check the code.")