# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class PatchEmbed3D(nn.Module):
    """
    Image to Patch Embedding
    """

    def __init__(
        self,
        patch_size=16,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size

        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x, **kwargs):
        B, C, T, H, W = x.shape
        if x.is_cuda:
            # the same projection as a GEMM over the unfolded patches: cuDNN runs this non-overlapping Conv3d
            # (kernel = stride) through an "indexed implicit gemm" kernel, ~40x slower than the equivalent
            # (B * N, C * t * p * p) x (C * t * p * p, embed_dim) matmul (H200, 128 clips of 2 x 256 x 512, fp16:
            # 15.6 ms -> <1 ms per training step). Token order (t, h, w) as the conv's flatten(2).transpose(1, 2).
            t, p = self.tubelet_size, self.patch_size
            patches = x.view(B, C, T // t, t, H // p, p, W // p, p).permute(0, 2, 4, 6, 1, 3, 5, 7)
            patches = patches.reshape(B, (T // t) * (H // p) * (W // p), C * t * p * p)
            return F.linear(patches, self.proj.weight.flatten(1), self.proj.bias)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
