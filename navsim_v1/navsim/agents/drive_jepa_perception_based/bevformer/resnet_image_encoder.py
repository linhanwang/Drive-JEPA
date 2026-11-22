import torch
import torch.nn as nn
import timm
from mmdet.models.necks.fpn import FPN

from .grid_mask import GridMask
from ..drive_jepa_config import DriveJEPAConfig


class ResNetImgEncoder(nn.Module):
    def __init__(self, config: DriveJEPAConfig, num_feature_levels=2):
        super().__init__()
        self.embed_dims = config.tf_d_model
        self.num_feature_levels = num_feature_levels
        self.num_cams = config.num_cams
        self.use_cams_embeds = True

        self.grid_mask = GridMask( True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = True

        self.img_backbone = timm.create_model(config.image_architecture, pretrained=True, features_only=True)

        self.num_outs = 1
        self.img_neck = FPN(
            in_channels=self.img_backbone.feature_info.channels()[-self.num_outs:],
            out_channels=self.embed_dims,
            start_level=0,
            add_extra_convs='on_output',
            num_outs=self.num_outs,
            relu_before_extra_convs=True
        )
        # NHWC conv weights/activations: cuDNN fp16 kernels run natively in channels_last (no nchw<->nhwc transposes)
        self.img_backbone.to(memory_format=torch.channels_last)
        self.img_neck.to(memory_format=torch.channels_last)
        self.level_embeds = nn.Parameter(torch.randn(self.num_feature_levels, self.embed_dims))
        self.cams_embeds = nn.Parameter(torch.randn([self.num_cams, self.embed_dims]))

    def _features(self, img):
        """(n, 3, H, W) -> the stride-32 FPN level (n, C, H / 32, W / 32)"""
        if self.use_grid_mask:
            img = self.grid_mask(img)
        img = img.contiguous(memory_format=torch.channels_last)
        img_feats = self.img_backbone(img)
        return self.img_neck(img_feats[-self.num_outs:])[-1]

    def forward(self, img, len_queue=None, **kwargs):
        """img: (B, N, 3, H, W), or a list of N (B, 3, H_i, W_i) cameras of possibly different sizes (multiples of
        32). Cameras of one size go through the backbone together; the feature maps are zero padded (bottom / right)
        to the largest, the padded cells being masked by img_valid in the encoder's point sampling."""
        if torch.is_tensor(img):
            B, N = img.shape[:2]
            img = list(img.unbind(1))
        else:
            B, N = img[0].shape[0], len(img)
        groups = {}
        for i, x in enumerate(img):
            groups.setdefault(tuple(x.shape[-2:]), []).append(i)
        Hf = max(h for h, _ in groups) // 32
        Wf = max(w for _, w in groups) // 32
        feat = None
        for (h, w), idx in groups.items():
            f = self._features(torch.cat([img[i] for i in idx], 0))  # (len(idx) * B, C, h / 32, w / 32)
            f = f.view(len(idx), B, *f.shape[1:]).transpose(0, 1)  # (B, n, C, hf, wf)
            if feat is None:
                feat = f.new_zeros(B, N, f.shape[2], Hf, Wf)
            feat[:, idx, :, :f.shape[-2], :f.shape[-1]] = f
        # only the last (stride-32) level is used
        B, N, C, H, W = feat.shape

        bs, num_cam, c, h, w = feat.shape
        spatial_shape = (h, w)
        feat = feat.flatten(3).permute(1, 0, 3, 2)  # num_cam, bs, h*w, c
        if self.use_cams_embeds:
            feat = feat + self.cams_embeds[:, None, None, :].to(feat.dtype)
        feat = feat + self.level_embeds[None, None, 0:1, :].to(feat.dtype)

        spatial_shape = torch.as_tensor(
            [spatial_shape], dtype=torch.long, device=feat.device)
        level_start_index = torch.cat((spatial_shape.new_zeros(
            (1,)), spatial_shape.prod(1).cumsum(0)[:-1]))

        feat_flatten = feat.permute(0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        return feat_flatten, spatial_shape, level_start_index, kwargs
