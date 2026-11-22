from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from .score_module.scorer import Scorer
from .traj_refiner import Traj_refiner
from .bevformer.simple_image_encoder import ImgEncoder
from .bevformer.resnet_image_encoder import ResNetImgEncoder
from .bevformer.transformer_decoder import MLP
from .drive_jepa_config import DriveJEPAConfig


class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        self._config = config
        self.poses_num=config.num_poses
        self.state_size=3

        if config.use_resnet:
            self._backbone = ResNetImgEncoder(config)
        else:
            self._backbone = ImgEncoder(config)

        self.command_num=config.command_num

        self.hist_encoding = nn.Linear(11, config.tf_d_model)

        self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)

        ref_num=config.ref_num

        shared_refiner=Traj_refiner(config)

        self._trajectory_head=nn.ModuleList([shared_refiner for _ in range(ref_num) ] )

        self.scorer = Scorer(config)

        self.b2d=config.b2d
        self.transform = self.make_transform()
        # ResNet path: NormalizeMultiviewImage(mean, std, to_rgb=True) of the reference feature builder, on the GPU
        self.register_buffer("resnet_mean", torch.tensor([123.675, 116.28, 103.53]).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("resnet_stdinv", (1 / torch.tensor([58.395, 57.12, 57.375], dtype=torch.float64))
                             .float().view(1, 1, 3, 1, 1), persistent=False)

    def resnet_images(self, cam: torch.Tensor) -> torch.Tensor:
        """one camera, uint8 (B, 3, h, w) as loaded (RGB) -> the reference's normalized float input, zero padded to a
        multiple of 32 (PadMultiViewImage(size_divisor=32, pad_val=0), after the normalization)"""
        x = cam.flip(1).float()  # to_rgb=True on an RGB-loaded image: channel swap, as the reference
        x = (x - self.resnet_mean[0]) * self.resnet_stdinv[0]
        h, w = x.shape[-2:]
        ph, pw = (-h) % 32, (-w) % 32
        if ph or pw:
            x = torch.nn.functional.pad(x, (0, pw, 0, ph))
        return x

    def make_transform(self):
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ego_status: torch.Tensor = features["ego_status"][:,-1]

        if self._config.use_resnet:  # the layout's cameras of the last frame, each at its own size
            camera_feature = [self.resnet_images(features[f"camera_feature_{i}"]) for i in range(self._config.num_cams)]
        else:  # front camera only, 2 frames
            features['lidar2img'] = features['lidar2img'][:, 1:2]
            cam_f_2 = features['camera_feature_2']
            cam_f_1 = features['camera_feature_1']
            if cam_f_2.dtype == torch.uint8:  # packed cache u8_images: ToTensor's k/255 done here (bit-identical)
                # divisor as a device tensor: CUDA division by a Python scalar multiplies by its reciprocal, 1 ulp off
                # ToTensor's division for half of the 256 values
                d = torch.tensor(255.0, device=cam_f_2.device)
                cam_f_2 = cam_f_2.float().div(d)
                cam_f_1 = cam_f_1.float().div(d)
            cam_f_2 = self.transform(cam_f_2)
            cam_f_1 = self.transform(cam_f_1)
            camera_feature = torch.cat([cam_f_2[:, None], cam_f_1[:, None]], dim=1)

        batch_size = ego_status.shape[0]

        if self.b2d:
            ego_status[:,1:3]=0

        image_feature = self._backbone(camera_feature,img_metas=features)  # b,64,64,64

        output={}

        ego_feature=self.hist_encoding(ego_status)[:,None]

        bev_feature =ego_feature+self.init_feature.weight[None]

        proposal_list = []

        for i, refine in enumerate(self._trajectory_head):
            bev_feature, proposal_list = refine(bev_feature, proposal_list,image_feature)

        proposals=proposal_list[-1]

        output["proposals"] = proposals
        output["proposal_list"] = proposal_list

        pred_logit,pred_logit2, pred_agents_states, pred_area_logit ,bev_semantic_map,agent_states,agent_labels= self.scorer(proposals, bev_feature)

        output["pred_logit"]=pred_logit
        output["pred_logit2"]=pred_logit2
        output["pred_agents_states"]=pred_agents_states
        output["pred_area_logit"]=pred_area_logit
        output["bev_semantic_map"]=bev_semantic_map
        output["agent_states"]=agent_states
        output["agent_labels"]=agent_labels

        if pred_logit2 is not None:
            pdm_score=(torch.sigmoid(pred_logit)+torch.sigmoid(pred_logit2))[:,:,-1]/2
        else:
            pdm_score=torch.sigmoid(pred_logit)[:,:,-1]

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output



