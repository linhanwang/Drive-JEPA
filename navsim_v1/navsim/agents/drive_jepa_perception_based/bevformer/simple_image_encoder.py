import torch
import torch.nn as nn
from einops import rearrange
import yaml
from vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder import init_module
import os

from .grid_mask import GridMask
from ..drive_jepa_config import DriveJEPAConfig

class ImgEncoder(nn.Module):
    def __init__(self, config: DriveJEPAConfig, num_feature_levels=2):
        super().__init__()
        self.embed_dims = config.tf_d_model
        self.num_feature_levels = num_feature_levels
        num_cams = 1

        self.num_cams = num_cams
        self.use_lidar=False

        self.grid_mask = GridMask( True, True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)
        self.use_grid_mask = True 
        
        image_architecture = "vit_large"
        pretrain_pt_path = f"{os.getenv('NAVSIM_EXP_ROOT')}/Drive-JEPA-cache/vitl_merge_3dataset_e50.pt"
        fname = "./vjepa2/configs/eval/vitl/in1k.yaml"
        with open(fname, "r") as y_file:
            params = yaml.load(y_file, Loader=yaml.FullLoader)

            resolution = (256, 512)
            model_kwargs = params["model_kwargs"]
            wrapper_kwargs = model_kwargs["wrapper_kwargs"]
            wrapper_kwargs["img_as_video_nframes"] = 2
            model_kwargs = model_kwargs["pretrain_kwargs"]
            model_kwargs["encoder"]["model_name"] = image_architecture
            self.img_backbone = init_module(resolution, pretrain_pt_path, model_kwargs, wrapper_kwargs, register_prehook=False)
        # the eval yaml turns it on: ~1/3 more ViT compute in the backward for less activation memory
        self.img_backbone.use_activation_checkpointing = config.vit_activation_checkpointing
        self._vit_fwd = None  # torch.compile'd ViT forward, see compile_backbone

        self.projector = nn.Linear(1024, self.embed_dims)

    def compile_backbone(self):
        """torch.compile the ViT (fuses the autocast casts / layernorm / RoPE ops). The compiled forward
        is a plain attribute, so the state_dict keeps its keys (no _orig_mod.)."""
        self._vit_fwd = torch.compile(self.img_backbone.forward)

    def _prepare_rope(self, clip):
        """Cache the RoPE cos/sin tables of this clip shape in every attention layer, in eager mode, before the compiled
        ViT forward runs (RoPEAttention.prepare_rope: inductor cannot compile the fp16 table for some grids)."""
        vit = self.img_backbone
        if not getattr(vit, "use_rope", False) or not vit.handle_nonsquare_inputs:
            return
        _, _, T, H, W = clip.shape
        hp, wp = H // vit.patch_size, W // vit.patch_size
        n = (T // vit.tubelet_size) * hp * wp
        dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else clip.dtype
        for blk in vit.blocks:
            blk.attn.prepare_rope(n, hp, wp, dtype, clip.device)

    def forward(self,img,len_queue=None,**kwargs):

        B, N, C, H, W = img.size()
        img = img.reshape(B * N, C, H, W)
        if self.use_grid_mask:
            img = self.grid_mask(img)
        img = rearrange(img, '(B N) C H W -> B C N H W', B=B)
        if self._vit_fwd is not None:
            self._prepare_rope(img)
        img_feat = (self._vit_fwd or self.img_backbone)(img)
        img_feat = self.projector(img_feat)
        img_feat = rearrange(img_feat, 'B (H W) C -> B C H W', H=16, W=32)

        BN, C, H, W = img_feat.size()
        feat = img_feat.view(B, int(BN / B), C, H, W)

        bs, num_cam, c, h, w = feat.shape#1,6,256,12,20
        spatial_shape = (h, w)
        feat = feat.flatten(3).permute(1, 0, 3, 2)#6,1,240,256
        #feat = feat +lidar2img_embed[:,:,None]

        shape_key = (spatial_shape, feat.device)
        if getattr(self, "_shape_key", None) != shape_key:  # constants: not a blocking H2D copy per call
            self._shape_key = shape_key
            self._spatial_shape = torch.as_tensor(
                [spatial_shape], dtype=torch.long, device=feat.device)
            self._level_start_index = torch.cat((self._spatial_shape.new_zeros(
                (1,)), self._spatial_shape.prod(1).cumsum(0)[:-1]))
        spatial_shape, level_start_index = self._spatial_shape, self._level_start_index

        feat_flatten = feat.permute(0, 2, 1, 3)  # (num_cam, H*W, bs, embed_dims)

        return feat_flatten, spatial_shape, level_start_index,kwargs
