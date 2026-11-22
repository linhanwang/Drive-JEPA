from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.planning.simulation.planner.pdm_planner.simulation_v2.pdm_simulator import PDMSimulator
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.evaluate.pdm_score import fast_transform_trajectory
from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_two_frame_extended_comfort,
)
from .bevformer.simple_image_encoder import ImgEncoder
from .bevformer.resnet_image_encoder import ResNetImgEncoder
from .drive_jepa_config import DriveJEPAConfig
from .score_module.scorer import Scorer
from .score_module.gpu_simulator import HAS_TRITON, WHEEL_BASE as GPU_WHEEL_BASE, GPUProposalSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array
from .traj_refiner import Traj_refiner

proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
simulator = PDMSimulator(proposal_sampling)

class DriveJEPAModel(nn.Module):
    def __init__(self, config: DriveJEPAConfig):
        super().__init__()
        self._config = config
        self.poses_num = config.num_poses
        self.state_size = 3

        if config.use_resnet:
            self._backbone = ResNetImgEncoder(config)
        else:
            self._backbone = ImgEncoder(config)
        self.hist_encoding = nn.Linear(11, config.tf_d_model)
        self.init_feature = nn.Embedding(self.poses_num * config.proposal_num, config.tf_d_model)

        shared_refiner = Traj_refiner(config)
        self._trajectory_head = nn.ModuleList([shared_refiner for _ in range(config.ref_num)])

        self.scorer = Scorer(config)

        self.transform = self.make_transform()
        self._gpu_simulator = None  # calibrate_score's simulation on the GPU, built on first use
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
        ego_status: torch.Tensor = features["ego_status"][:, -1]

        if self._config.use_resnet:  # the layout's cameras of the last frame, each at its own size
            camera_feature = [self.resnet_images(features[f"camera_feature_{i}"]) for i in range(self._config.num_cams)]
        else:  # front camera only, 2 frames
            features["lidar2img"] = features["lidar2img"][:, 1:2]
            cam_f_2 = features["camera_feature_2"]
            cam_f_1 = features["camera_feature_1"]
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
        image_feature = self._backbone(camera_feature, img_metas=features)  # b,64,64,64
        ego_feature = self.hist_encoding(ego_status)[:, None]
        bev_feature = ego_feature + self.init_feature.weight[None]

        proposal_list = []
        for _, refine in enumerate(self._trajectory_head):
            bev_feature, proposals = refine(bev_feature, image_feature)
            proposal_list.append(proposals)

        proposals = proposal_list[-1]

        pred_logit, pred_agents_states, pred_area_logit, bev_semantic_map, agent_states, agent_labels = self.scorer(
            proposals, bev_feature
        )

        output = {}
        output["proposals"] = proposals
        output["proposal_list"] = proposal_list
        output["pred_logit"] = pred_logit
        output["pred_agents_states"] = pred_agents_states
        output["pred_area_logit"] = pred_area_logit
        output["bev_semantic_map"] = bev_semantic_map
        output["agent_states"] = agent_states
        output["agent_labels"] = agent_labels

        pdm_score = torch.sigmoid(pred_logit)[:, :, -1]
        
        if 'past_ego_simulated_states' in features and features['past_ego_simulated_states'] is not None:
            pdm_score = self.calibrate_score(features, proposals, pdm_score)

        token = torch.argmax(pdm_score, dim=1)
        trajectory = proposals[torch.arange(batch_size), token]

        output["trajectory"] = trajectory
        output["pdm_score"] = pdm_score

        return output
    
    def calibrate_score(self, features, proposals, pdm_score):
        past_ego_simulated_states = features['past_ego_simulated_states']
        observation_interval = features['observation_interval']
        metric_cache: MetricCache = features['metric_cache']
        initial_ego_state = metric_cache.ego_state

        if past_ego_simulated_states is None:
            return pdm_score
        
        # 1. simulate states; 2. calculate EC; 3. Calibrate pdm_score
        if (HAS_TRITON and proposals.is_cuda
                and initial_ego_state.car_footprint.vehicle_parameters.wheel_base == GPU_WHEEL_BASE):
            if self._gpu_simulator is None:
                self._gpu_simulator = GPUProposalSimulator(proposals.device)
            ego = torch.from_numpy(ego_state_to_state_array(initial_ego_state)).to(proposals.device)
            simulated_states = self._gpu_simulator(proposals.squeeze(0), ego).cpu().numpy()  # (P, 41, 11)
        else:
            trajectory_states = []
            for model_trajectory in proposals.squeeze():
                pred_states = fast_transform_trajectory(Trajectory(model_trajectory.float().cpu().numpy()), simulator.proposal_sampling, initial_ego_state)
                trajectory_states.append(pred_states)

            trajectory_states = np.stack(trajectory_states, axis=0)
            extended = np.zeros((*trajectory_states.shape[:-1], 11), dtype=trajectory_states.dtype)
            extended[:, :, :3] = trajectory_states

            simulated_states = simulator.simulate_proposals(extended, initial_ego_state)#32,41,11

        interval_length = 0.1
        overlap_start = int(observation_interval / interval_length)
        assert past_ego_simulated_states.shape == simulated_states.shape[1:], "Trajectories must be of equal length"

        # the overlapping part of the previous plan's and each proposal's simulation, on aligned time steps
        next_states_overlap = simulated_states[:, :-overlap_start]
        current_states_overlap = np.broadcast_to(past_ego_simulated_states[overlap_start:], next_states_overlap.shape)
        time_point_s = np.arange(next_states_overlap.shape[1]) * interval_length

        # two-frame extended comfort of all proposals in one call (per row: the same values as one call per proposal)
        two_frame_comfort = ego_is_two_frame_extended_comfort(
            current_states_overlap, next_states_overlap, time_point_s
        ).astype(np.float64)
        pdm_score = (14.0 * pdm_score + 2.0 * torch.from_numpy(two_frame_comfort).to(pdm_score)) / 16.0

        return pdm_score
