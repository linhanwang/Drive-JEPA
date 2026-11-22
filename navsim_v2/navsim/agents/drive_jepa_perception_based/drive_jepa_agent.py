from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Union

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.drive_jepa_perception_based.drive_jepa_config import DriveJEPAConfig
from navsim.agents.drive_jepa_perception_based.drive_jepa_features import DriveJEPAFeatureBuilder, DriveJEPATargetBuilder
from navsim.agents.drive_jepa_perception_based.drive_jepa_model import DriveJEPAModel
from navsim.agents.transfuser.transfuser_loss import _agent_loss
from navsim.common.dataclasses import SensorConfig
from navsim.planning.training.packed_cache import metric_cache_refs, metric_cache_root
from navsim.common.utils import mean_time_every_5_calls



class DriveJEPAAgent(AbstractAgent):
    def __init__(
        self,
        config: DriveJEPAConfig,
        lr: float,
        checkpoint_path: str = None,
        cache_data: bool = False,
    ):
        """
        :param cache_data: only the feature/target builders are used (dataset caching): no model, no score pool
        """
        super().__init__(config.trajectory_sampling)
        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path

        if not cache_data:
            self._pad_model = DriveJEPAModel(config)
            if config.compile_backbone and self._checkpoint_path == "":  # training
                self._pad_model._backbone.compile_backbone()

        if not cache_data and self._checkpoint_path == "":  # only for training
            self.bce_logit_loss = nn.BCEWithLogitsLoss()
            self.gpu_score = bool(config.gpu_score)

            if self.gpu_score:
                from .score_module.navsim_score_gpu import ScoreCache, score_cache_root
                score_cache_dir = score_cache_root(os.getenv("NAVSIM_EXP_ROOT") + "/train_metric_cache_v2_gpu")
                if not os.path.isdir(score_cache_dir):
                    raise FileNotFoundError(
                        f"numeric metric cache {score_cache_dir} not found: download it from "
                        "https://huggingface.co/datasets/LinhanWang/Drive-JEPA-packed or build it with "
                        "scripts/misc/build_score_cache.py (NAVSIM_SCORE_CACHE overrides the location)")
                self._score_cache = ScoreCache(score_cache_dir)
                self._gpu_scorer = None  # built on the first compute_score, on the proposals' device
                metric_cache_paths = {t: t for t in self._score_cache.tokens}  # the tokens with a metric cache
            else:  # the process pool over the v2 metric cache pickles (packed or per-sample, NAVSIM_METRIC_CACHE)
                from .score_module.compute_navsim_score import get_scores
                self.get_scores = get_scores
                self.persistent_pool = ProcessPoolExecutor(max_workers=16)
                metric_cache_paths = metric_cache_refs(
                    metric_cache_root(os.getenv("NAVSIM_EXP_ROOT") + "/Drive-JEPA-cache/train_metric_cache_v2_pruned"), "v2")
            self.train_metric_cache_paths = metric_cache_paths
            self.test_metric_cache_paths = metric_cache_paths
        
        poses = np.load("./data/8192.npy")
        self.anchors = poses[:, 4::5]

    def name(self) -> str:
        """Inherited, see superclass."""
        return 'drive_jepa_perception_based_agent' 

    def initialize(self) -> None:
        """Inherited, see superclass."""

        if self._checkpoint_path != "":
            if torch.cuda.is_available():
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
            else:
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))[
                    "state_dict"
                ]
            self.load_state_dict({k.replace("agent._pad_model", "_pad_model"): v for k, v in state_dict.items()})

    def get_sensor_config(self):
        """Inherited, see superclass."""
        return SensorConfig(
            cam_f0=[3] if self._config.use_resnet else [2, 3],
            cam_l0=[3],
            cam_l1=[],
            cam_l2=[],
            cam_r0=[3],
            cam_r1=[],
            cam_r2=[],
            cam_b0=[] if self._config.use_resnet and self._config.image_layout == "front3" else [3],
            lidar_pc=[],
        )

    def get_target_builders(self):
        return [DriveJEPATargetBuilder(config=self._config)]

    def get_feature_builders(self):
        return [DriveJEPAFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._pad_model(features)

    def worker_map(self, data_points):
        # Split data_points into chunks of size 2
        chunks = [data_points[i : i + 2] for i in range(0, len(data_points), 2)]

        # Submit all tasks at once and collect results more efficiently
        futures = [self.persistent_pool.submit(self.get_scores, chunk) for chunk in chunks]

        # Use list comprehension with extend for faster flattening
        all_res = [item for future in futures for item in future.result()]

        return all_res

    def compute_score(self, targets, proposals, test=True):
        if self.training:
            metric_cache_paths = self.train_metric_cache_paths
        else:
            metric_cache_paths = self.test_metric_cache_paths

        target_trajectory = targets["trajectory"]
        proposals = proposals.detach()

        if self.gpu_score:
            if self._gpu_scorer is None:
                from .score_module.navsim_score_gpu import NavsimScoreGPU
                self._gpu_scorer = NavsimScoreGPU(self._score_cache, proposals.device)
            scores, key_agent_corners, key_agent_labels, all_ego_areas = self._gpu_scorer(proposals, targets["token"])
            target_scores = scores.float()
            final_scores = target_scores[:, :, -1]
            best_scores = torch.amax(final_scores, dim=-1)
            if test:
                l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]
                return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
            scores_index = [self._score_cache.scores_index(token) for token in targets["token"]]
            return (final_scores, best_scores, target_scores, key_agent_corners.float(), key_agent_labels,
                    all_ego_areas, scores_index)

        data_points = [
            {"token": metric_cache_paths[token], "poses": poses, "test": test}
            for token, poses in zip(targets["token"], proposals.float().cpu().numpy())
        ]

        all_res = self.worker_map(data_points)

        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)
        final_scores = target_scores[:, :, -1]
        best_scores = torch.amax(final_scores, dim=-1)
        scores_index = [res[-1] for res in all_res]

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]
            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)
            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)
            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)
            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas, scores_index

    def score_loss(self, pred_logit, agents_state, pred_area_logits, target_scores, gt_states, gt_valid, gt_ego_areas):
        if agents_state is not None:
            pred_states = agents_state[..., :-1].reshape(gt_states.shape)
            pred_logits = agents_state[..., -1:].reshape(gt_valid.shape)

            # mean L1 over the valid key agents, as a masked sum: `l1[gt_valid].mean()` is a nonzero() host sync
            l1 = F.l1_loss(pred_states, gt_states, reduction="none")
            mask = gt_valid.reshape(gt_valid.shape + (1,) * (l1.dim() - gt_valid.dim()))
            n_elem = gt_valid.sum() * (l1.numel() // gt_valid.numel())
            pred_l1_loss = (l1 * mask).sum() / n_elem.clamp(min=1)  # 0 when nothing is valid

            pred_ce_loss = F.binary_cross_entropy_with_logits(pred_logits, gt_valid.to(torch.float32), reduction="mean")

        else:
            pred_ce_loss = 0
            pred_l1_loss = 0

        if pred_area_logits is not None:
            pred_area_logits = pred_area_logits.reshape(gt_ego_areas.shape)

            pred_area_loss = F.binary_cross_entropy_with_logits(
                pred_area_logits, gt_ego_areas.to(torch.float32), reduction="mean"
            )
        else:
            pred_area_loss = 0

        sub_score_loss = self.bce_logit_loss(
            pred_logit, target_scores[..., -pred_logit.shape[-1] :]
        )  # .mean()[..., -6:]
        final_score_loss = self.bce_logit_loss(pred_logit[..., -1], target_scores[..., -1])  # .mean()

        return sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss

    def diversity_loss(self, proposals):
        dist = torch.linalg.norm(proposals[:, :, None] - proposals[:, None], dim=-1, ord=1).mean(-1)

        dist = dist + (dist == 0)

        # dist[dist==0]=10000

        inter_loss = -dist.amin(1).amin(1).mean()

        return inter_loss
        
    def trajectory_loss_topk(self, proposals, proposal_list, target_trajectory, config, final_scores): 
        with torch.no_grad():
            # Select top-k proposals per batch element based on final_scores
            k = min(4, proposals.size(1))
            topk_scores, topk_indices = torch.topk(final_scores, k=k, dim=1)
            topk_proposals = proposals.gather(
                dim=1,
                index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.size(2), proposals.size(3)),
            )

        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        for proposals_i in proposal_list:
            # original loss using ground-truth trajectory (kept but unused)
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            # Compute loss for each of the top-k proposals used as target_trajectory,
            # weighted directly by their scores in [0, 1] (no normalization).
            diff = proposals_i[:, None] - topk_proposals[:, :, None]  # (B, k, P, T, D)
            per_k_min = (
                torch.linalg.norm(diff, dim=-1, ord=1)  # (B, k, P, T)
                .mean(-1)                               # (B, k, P)
                .amin(-1)                               # (B, k)
            )
            weighted_per_k = per_k_min * topk_scores    # (B, k)
            min_loss += weighted_per_k.sum(dim=1).mean()  # scalar
            min_loss = 0.5 * min_loss

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list

    def _anchors_on(self, device, dtype):
        # torch copy of self.anchors kept on the training device (plain attribute: not part of the state_dict)
        cached = getattr(self, "_anchors_t", None)
        if cached is None or cached.device != device or cached.dtype != dtype:
            self._anchors_t = cached = torch.from_numpy(self.anchors).to(device=device, dtype=dtype)
        return cached

    def trajectory_loss_anchors(self, proposal_list, target_trajectory, config, scores_index, num_pseudo=4):
        trajectory_loss = 0

        min_loss_list = []
        inter_loss_list = []
        # zip with scores_index: one iteration per refinement stage (the batch is larger than the number of stages)
        for proposals_i, _ in zip(proposal_list, scores_index):
            min_loss = (
                torch.linalg.norm(proposals_i - target_trajectory[:, None], dim=-1, ord=1)
                .mean(-1)
                .amin(1)
                .mean()
            )

            # Use scores_index to build pseudo targets from anchors: up to num_pseudo sampled anchors per sample (same
            # np.random draws as the per-sample loop it replaces, but one host->device copy and one batched loss)
            K = num_pseudo
            sampled = np.zeros((len(scores_index), K), dtype=np.int64)
            valid = np.zeros((len(scores_index), K), dtype=bool)
            for i, idx_arr in enumerate(scores_index):
                if idx_arr.shape[0] > K:
                    sampled_idx = np.random.choice(idx_arr, size=K, replace=False)
                else:
                    sampled_idx = idx_arr
                sampled[i, :len(sampled_idx)] = sampled_idx
                valid[i, :len(sampled_idx)] = True

            anchors = self._anchors_on(proposals_i.device, proposals_i.dtype)
            pseudo_targets = anchors[torch.from_numpy(sampled).to(proposals_i.device)]  # (B, K, T, D)
            valid_t = torch.from_numpy(valid).to(proposals_i.device)

            # proposals_i: (B, P, T, D) -> per (sample, anchor): min over proposals of the mean L1 distance
            diff = proposals_i[:, None] - pseudo_targets[:, :, None]  # (B, K, P, T, D)
            per_anchor = torch.linalg.norm(diff, dim=-1, ord=1).mean(-1).amin(-1)  # (B, K)
            # mean over each sample's valid anchors, summed over the samples (0 for a sample without anchors)
            pseudo_min_loss = ((per_anchor * valid_t).sum(-1) / valid_t.sum(-1).clamp(min=1)).sum()

            min_loss += 0.5 * pseudo_min_loss / len(scores_index)

            inter_loss = self.diversity_loss(proposals_i)
            trajectory_loss = config.prev_weight * trajectory_loss + min_loss + inter_loss * config.inter_weight

            min_loss_list.append(min_loss)
            inter_loss_list.append(inter_loss)

        return trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list
    
    def pad_loss(self, targets: Dict[str, torch.Tensor], pred: Dict[str, torch.Tensor], config: DriveJEPAConfig):
        proposals = pred["proposals"]
        proposal_list = pred["proposal_list"]
        target_trajectory = targets["trajectory"]

        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas, scores_index = self.compute_score(
            targets, proposals.detach(), test=False
        )
        
        proposals = proposals.detach()
        
        trajectory_loss, min_loss, inter_loss, min_loss_list, inter_loss_list = self.trajectory_loss_anchors(proposal_list, target_trajectory, config, scores_index, num_pseudo=config.num_pseudo_targets)

        min_loss0 = min_loss_list[0]
        inter_loss0 = inter_loss_list[0]
        # min_loss1 = min_loss_list[1]
        # inter_loss1 = inter_loss_list[1]

        if "pred_logit" in pred.keys():
            sub_score_loss, final_score_loss, pred_ce_loss, pred_l1_loss, pred_area_loss = self.score_loss(
                pred["pred_logit"],
                pred["pred_agents_states"],
                pred["pred_area_logit"],
                target_scores,
                gt_states,
                gt_valid,
                gt_ego_areas,
            )
        else:
            sub_score_loss = final_score_loss = pred_ce_loss = pred_l1_loss = pred_area_loss = 0

        if pred["agent_states"] is not None:
            agent_class_loss, agent_box_loss = _agent_loss(targets, pred, config)
        else:
            agent_class_loss = 0
            agent_box_loss = 0

        if pred["bev_semantic_map"] is not None:
            bev_semantic_loss = F.cross_entropy(pred["bev_semantic_map"], targets["bev_semantic_map"].long())
        else:
            bev_semantic_loss = 0

        loss = (
            config.trajectory_weight * trajectory_loss
            + config.sub_score_weight * sub_score_loss
            + config.final_score_weight * final_score_loss
            + config.pred_ce_weight * pred_ce_loss
            + config.pred_l1_weight * pred_l1_loss
            + config.pred_area_weight * pred_area_loss
            + config.agent_class_weight * agent_class_loss
            + config.agent_box_weight * agent_box_loss
            + config.bev_semantic_weight * bev_semantic_loss
        )

        pdm_score = pred["pdm_score"].detach()
        top_proposals = torch.argmax(pdm_score, dim=1)
        score = final_scores[np.arange(len(final_scores)), top_proposals].mean()
        best_score = best_scores.mean()

        loss_dict = {
            "loss": loss,
            "trajectory_loss": trajectory_loss,
            "sub_score_loss": sub_score_loss,
            "final_score_loss": final_score_loss,
            "pred_ce_loss": pred_ce_loss,
            "pred_l1_loss": pred_l1_loss,
            "pred_area_loss": pred_area_loss,
            "inter_loss0": inter_loss0,
            "inter_loss": inter_loss,
            "min_loss0": min_loss0,
            "min_loss": min_loss,
            "score": score,
            "best_score": best_score,
        }

        return loss_dict

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, torch.Tensor],
    ) -> Dict:
        return self.pad_loss(targets, pred, self._config)

    def get_optimizers(self):
        # Smaller lr for vjepa encoder
        # default (foreach) Adam: fused=True is slower here (torch 2.1, RTX 4090: 48 vs 28 ms per step for the ~300M
        # parameters with GradScaler) and saves no host sync (foreach keeps the step counters on the CPU)
        return torch.optim.Adam(
            [
                {"params": self._pad_model._backbone.parameters(), "lr": self._config.backbone_lr_mult * self._lr},
                {"params": [p for n, p in self._pad_model.named_parameters() if "backbone" not in n], "lr": self._lr},
            ],
            lr=self._lr,
        )

    def get_training_callbacks(self):
        return []

    def __del__(self):
        """Cleanup persistent pool on deletion."""
        if hasattr(self, "persistent_pool"):
            self.persistent_pool.shutdown(wait=True)
