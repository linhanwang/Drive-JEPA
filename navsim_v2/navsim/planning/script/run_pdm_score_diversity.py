import logging
import lzma
import os
import pickle
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

import torch
import torch.nn as nn
import hydra
import numpy as np
np.bool = np.bool_

import pandas as pd
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig, Trajectory
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.training.packed_cache import PackedCacheDataset, load_metric_cache, metric_cache_refs
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_two_frame_extended_comfort,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    WeightedMetricIndex,
)
from navsim.traffic_agents_policies.abstract_traffic_agents_policy import (
    AbstractTrafficAgentsPolicy,
)

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def _disk_offsets(radius_px: int):
    """Integer (dy, dx) offsets inside a disk of radius_px."""
    if radius_px <= 0:
        return [(0, 0)]
    r = radius_px
    ys, xs = np.ogrid[-r:r+1, -r:r+1]
    mask = xs*xs + ys*ys <= r*r
    coords = np.argwhere(mask)
    # coords are in [0..2r], shift to [-r..r]
    coords = coords - r
    return [tuple(c) for c in coords]  # (dy, dx)

def _binary_dilate_disk(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Binary dilation using OR over disk shifts. Pure NumPy."""
    if radius_px <= 0:
        return mask
    H, W = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    offsets = _disk_offsets(radius_px)

    for dy, dx in offsets:
        y0_src = max(0, -dy)
        y1_src = min(H, H - dy)
        x0_src = max(0, -dx)
        x1_src = min(W, W - dx)

        y0_dst = y0_src + dy
        y1_dst = y1_src + dy
        x0_dst = x0_src + dx
        x1_dst = x1_src + dx

        out[y0_dst:y1_dst, x0_dst:x1_dst] |= mask[y0_src:y1_src, x0_src:x1_src]

    return out

def _rasterize_polyline(points_xy: np.ndarray, x_min, y_min, res, H, W, sample_step_m):
    """
    Rasterize a polyline given by points_xy (T,2) into a thin boolean mask.
    Sampling along segments avoids gaps.
    """
    mask = np.zeros((H, W), dtype=bool)

    for k in range(len(points_xy) - 1):
        p0 = points_xy[k]
        p1 = points_xy[k + 1]
        seg = p1 - p0
        L = float(np.linalg.norm(seg))
        if L < 1e-9:
            # single point
            xs = np.array([p0[0]])
            ys = np.array([p0[1]])
        else:
            n = int(np.ceil(L / sample_step_m)) + 1
            ts = np.linspace(0.0, 1.0, n, dtype=np.float32)
            xs = p0[0] + ts * seg[0]
            ys = p0[1] + ts * seg[1]

        # to pixel indices
        us = ((xs - x_min) / res).astype(np.int32)
        vs = ((ys - y_min) / res).astype(np.int32)

        valid = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        us = us[valid]
        vs = vs[valid]
        mask[vs, us] = True

    return mask

def miou_diversity_from_proposals(
    proposals: np.ndarray,
    line_width_m: float = 2.0,
    res_m_per_px: float = 0.2,
    margin_m: float = 5.0,
    return_pairwise: bool = False,
):
    """
    proposals: (N, T, 3) with (x, y, heading). Uses only x,y for IoU.
    line_width_m: full width in meters (buffer radius = width/2).
    res_m_per_px: BEV resolution, meters per pixel.
    margin_m: extra padding around min/max bounds.
    """
    assert proposals.ndim == 3 and proposals.shape[-1] == 3
    N, T, _ = proposals.shape
    xy = proposals[..., :2].astype(np.float32)

    # Bounds from data + margin + half-width so dilation doesn't clip
    half_w = 0.5 * line_width_m  # if you meant radius=2m, set half_w = line_width_m
    x_min = float(xy[..., 0].min() - margin_m - half_w)
    x_max = float(xy[..., 0].max() + margin_m + half_w)
    y_min = float(xy[..., 1].min() - margin_m - half_w)
    y_max = float(xy[..., 1].max() + margin_m + half_w)

    W = int(np.ceil((x_max - x_min) / res_m_per_px)) + 1
    H = int(np.ceil((y_max - y_min) / res_m_per_px)) + 1

    # Rasterize each proposal -> thin mask -> dilate to width
    radius_px = int(np.ceil(half_w / res_m_per_px))
    sample_step = 0.5 * res_m_per_px  # denser than grid to avoid holes

    masks = np.zeros((N, H, W), dtype=bool)
    for i in range(N):
        thin = _rasterize_polyline(xy[i], x_min, y_min, res_m_per_px, H, W, sample_step)
        thick = _binary_dilate_disk(thin, radius_px)
        masks[i] = thick

    # Pairwise IoU
    # (Compute sums once for speed)
    areas = masks.reshape(N, -1).sum(axis=1).astype(np.int64)

    ious = []
    if return_pairwise:
        pair_iou = np.ones((N, N), dtype=np.float32)

    for i in range(N):
        mi = masks[i]
        ai = areas[i]
        for j in range(i + 1, N):
            inter = np.logical_and(mi, masks[j]).sum(dtype=np.int64)
            union = ai + areas[j] - inter
            iou = float(inter / union) if union > 0 else 1.0
            ious.append(iou)
            if return_pairwise:
                pair_iou[i, j] = pair_iou[j, i] = iou

    ious = np.array(ious, dtype=np.float32)
    mean_iou = float(ious.mean()) if ious.size else 1.0
    p5_iou = float(np.percentile(ious, 5)) if ious.size else 1.0

    # Diversity is the complement of similarity
    diversity_mean = 1.0 - mean_iou
    diversity_p5 = 1.0 - p5_iou

    out = {
        "diversity_mean": diversity_mean,  # in [0,1]
        "diversity_p5": diversity_p5,      # anti-collapse, in [0,1]
        "mean_iou": mean_iou,
        "p5_iou": p5_iou,
        "grid_H": H,
        "grid_W": W,
        "res_m_per_px": res_m_per_px,
        "line_width_m": line_width_m,
        "radius_px": radius_px,
        "bounds_xy": (x_min, x_max, y_min, y_max),
    }
    if return_pairwise:
        out["pairwise_iou"] = pair_iou
    return out


def move_all_modules_to_gpu(instance):
    """
    Move all nn.Module attributes of a class instance to GPU.
    """
    for attr_name in dir(instance):
        attr = getattr(instance, attr_name)
        if isinstance(attr, nn.Module):
            setattr(instance, attr_name, attr.cuda())

def run_pdm_score(
    args: List[Dict[str, Union[List[str], DictConfig]]]
) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    agent.eval()

    move_all_modules_to_gpu(agent)

    traffic_agents_policy: AbstractTrafficAgentsPolicy = instantiate(
        cfg.traffic_agents_policy, simulator.proposal_sampling
    )
    # metric cache per-sample or packed; feature_cache_path: agent inputs from a packed feature cache instead of the
    # sensor blobs (as in run_pdm_score_sequential.py)
    metric_cache_paths = metric_cache_refs(cfg.metric_cache_path, "v2")
    feature_cache_path = cfg.get("feature_cache_path")
    if feature_cache_path:
        feature_cache = PackedCacheDataset(feature_cache_path, agent.get_feature_builders(), [], log_names=log_names)
        feature_rows = {t: i for i, t in enumerate(feature_cache.tokens)}
        tokens_to_evaluate = list(set(tokens) & set(feature_rows) & set(metric_cache_paths))
    else:
        scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
        scene_filter.log_names = log_names
        scene_filter.tokens = tokens
        scene_loader = SceneLoader(
            sensor_blobs_path=Path(cfg.sensor_blobs_path),
            data_path=Path(cfg.navsim_log_path),
            synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
            scene_filter=scene_filter,
            sensor_config=agent.get_sensor_config(),
        )
        tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_paths))

    pdm_results: List[pd.DataFrame] = []
    for idx, (token) in enumerate(tokens_to_evaluate):
        logger.info(
            f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
        )
        try:
            metric_cache: MetricCache = load_metric_cache(metric_cache_paths[token])

            if feature_cache_path:
                features, _ = feature_cache[feature_rows[token]]
                features = {k: v.unsqueeze(0).cuda() for k, v in features.items()}
                with torch.no_grad():
                    predictions = agent.forward(features)
                    proposals = predictions['proposals'].squeeze(0).cpu().numpy()
                    poses = predictions["trajectory"].squeeze(0).cpu().numpy()
                trajectory = Trajectory(poses)
                diversity = miou_diversity_from_proposals(proposals)['diversity_mean']
            elif agent.requires_scene:
                agent_input = scene_loader.get_agent_input_from_token(token)
                scene = scene_loader.get_scene_from_token(token)
                trajectory = agent.compute_trajectory(agent_input, scene)
            else:
                # trajectory = agent.compute_trajectory(agent_input)
                agent_input = scene_loader.get_agent_input_from_token(token)
                agent.eval()
                features: Dict[str, torch.Tensor] = {}
                # build features
                for builder in agent.get_feature_builders():
                    features.update(builder.compute_features(agent_input))

                # add batch dimension
                features = {k: v.unsqueeze(0).cuda() for k, v in features.items()}

                # forward pass
                with torch.no_grad():
                    predictions = agent.forward(features)
                    proposals = predictions['proposals'].squeeze(0).cpu().numpy()
                    # pdm_score = predictions['pdm_score'].squeeze(0).cpu().numpy()
                    poses = predictions["trajectory"].squeeze(0).cpu().numpy()

                # extract trajectory
                trajectory = Trajectory(poses)
            
                diversity = miou_diversity_from_proposals(proposals)['diversity_mean']

            score_row, ego_simulated_states = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
                traffic_agents_policy=traffic_agents_policy,
            )
            score_row["valid"] = True
            score_row["diversity"] = diversity
            score_row["log_name"] = metric_cache.log_name
            score_row["frame_type"] = metric_cache.scene_type
            score_row["start_time"] = metric_cache.timepoint.time_s
            end_pose = StateSE2(
                x=trajectory.poses[-1, 0],
                y=trajectory.poses[-1, 0],
                heading=trajectory.poses[-1, 0],
            )
            absolute_endpoint = relative_to_absolute_poses(
                metric_cache.ego_state.rear_axle, [end_pose]
            )[0]
            score_row["endpoint_x"] = absolute_endpoint.x
            score_row["endpoint_y"] = absolute_endpoint.y
            score_row["start_point_x"] = metric_cache.ego_state.rear_axle.x
            score_row["start_point_y"] = metric_cache.ego_state.rear_axle.y
            score_row["ego_simulated_states"] = [
                ego_simulated_states
            ]  # used for two-frames extended comfort

        except Exception:
            logger.warning(f"----------- Agent failed for token {token}:")
            traceback.print_exc()
            score_row = pd.DataFrame([PDMResults.get_empty_results()])
            score_row["valid"] = False
        score_row["token"] = token

        pdm_results.append(score_row)
    return pdm_results


def infer_two_stage_mapping(
    score_df: pd.DataFrame, first_stage_duration: float
) -> pd.DataFrame:
    initial_frames = score_df[
        (score_df["valid"]) & (score_df["frame_type"] == SceneFrameType.ORIGINAL)
    ]

    two_stage_mapping = {}
    for _, row in initial_frames.iterrows():
        # Filter tokens in the same log starting at least T seconds later
        earliest_second_stage_start_time = (
            row["start_time"] + first_stage_duration - 0.05
        )
        latest_second_stage_start_time = row["start_time"] + first_stage_duration + 0.05
        second_stage_tokens: pd.DataFrame = score_df[
            (score_df["log_name"] == row["log_name"])
            & (score_df["start_time"] <= latest_second_stage_start_time)
            & (score_df["start_time"] >= earliest_second_stage_start_time)
            & (score_df["valid"])
            & (score_df["frame_type"] == SceneFrameType.SYNTHETIC)
        ]["token"].to_list()

        two_stage_mapping[row["token"]] = second_stage_tokens
    return two_stage_mapping


def validate_two_stage_mapping(
    score_df: pd.DataFrame,
    two_stage_mapping: Dict[str, List[str]],
    validate_start_times: bool = True,
) -> None:
    # make sure all tokens are unique
    all_tokens = [
        token for tokens in two_stage_mapping.values() for token in tokens
    ] + list(two_stage_mapping.keys())
    assert len(all_tokens) == len(
        set(all_tokens)
    ), "Tokens in the two stage mapping are not unique."

    # make sure all tokens are in the score dataframe
    assert set(all_tokens) == set(score_df["token"]), (
        f"Tokens in the two stage aggregation mapping and the results are not the same. "
        f"Missing tokens in the mapping: {set(all_tokens) - set(score_df['token'])}."
        f"Missing tokens in the results: {set(score_df['token']) - set(all_tokens)}."
    )

    # make sure subsequent tokens belong to the same log
    # make sure first stage and second stage tokens are 4s apart
    for first_stage_token, second_stage_tokens in two_stage_mapping.items():
        first_stage_log_name = score_df[score_df["token"] == first_stage_token].iloc[0][
            "log_name"
        ]
        if validate_start_times:
            first_stage_start_time = score_df[
                score_df["token"] == first_stage_token
            ].iloc[0]["start_time"]
        else:
            first_stage_start_time = 0.0
        for second_stage_token in second_stage_tokens:
            second_stage_log_name = score_df[
                score_df["token"] == second_stage_token
            ].iloc[0]["log_name"]
            if validate_start_times:
                second_stage_start_time = score_df[
                    score_df["token"] == second_stage_token
                ].iloc[0]["start_time"]
            else:
                second_stage_start_time = 4.0
            assert first_stage_log_name == second_stage_log_name, (
                f"Tokens {first_stage_token} and {second_stage_token} belong to different logs."
                f"First stage log: {first_stage_log_name}, second stage log: {second_stage_log_name}."
            )
            assert (
                np.abs(second_stage_start_time - first_stage_start_time - 4.0) < 0.05
            ), (
                f"Tokens {first_stage_token} and {second_stage_token} are not 4s apart."
                f"First stage start time: {first_stage_start_time}, second stage start time: {second_stage_start_time}."
            )

    # make sure the frame_type of all first_stage tokens is ORIGINAL and all second_stage tokens is SYNTHETIC
    first_stage_tokens = list(two_stage_mapping.keys())
    second_stage_tokens = [
        token for tokens in two_stage_mapping.values() for token in tokens
    ]
    first_stage_types = score_df.loc[
        score_df["token"].isin(first_stage_tokens), "frame_type"
    ]
    second_stage_types = score_df.loc[
        score_df["token"].isin(second_stage_tokens), "frame_type"
    ]
    assert (
        first_stage_types == SceneFrameType.ORIGINAL
    ).all(), "Some first-stage tokens are not of type ORIGINAL."
    assert (
        second_stage_types == SceneFrameType.SYNTHETIC
    ).all(), "Some second-stage tokens are not of type SYNTHETIC."


def calculate_pseudo_closed_loop_weights(
    score_df: pd.DataFrame, two_stage_mapping: Dict[str, List[str]]
) -> pd.DataFrame:
    """
    Calculate two stage scores for each scenario.
    :param score_rows: List of dataframes containing scores for each scenario.
    :param first_stage_duration: Duration of the first stage in seconds.
    """
    pd.options.mode.copy_on_write = True

    def _calc_distance(x1, y1, x2, y2):
        return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    first_stage_tokens = list(two_stage_mapping.keys())

    weights = []
    for first_stage_token in first_stage_tokens:
        first_stage_row = score_df[score_df["token"] == first_stage_token].iloc[0]
        second_stage_tokens = two_stage_mapping[first_stage_token]
        # set weight of first stage to one
        weights.append(pd.DataFrame([{"token": first_stage_token, "weight": 1.0}]))
        # compute weights for second stage
        second_stage_scores: pd.DataFrame = score_df[
            (score_df["token"].isin(second_stage_tokens))
        ]
        second_stage_scores["distance"] = second_stage_scores.apply(
            lambda x: _calc_distance(
                first_stage_row["endpoint_x"],
                first_stage_row["endpoint_y"],
                x["start_point_x"],
                x["start_point_y"],
            ),
            axis=1,
        )
        second_stage_scores["weight"] = second_stage_scores["distance"].apply(
            lambda x: np.exp(-x)
        )
        second_stage_scores["weight"] = (
            second_stage_scores["weight"] / second_stage_scores["weight"].sum()
        )

        weights.append(second_stage_scores[["token", "weight"]])

    weights = pd.concat(weights)
    weights["weight"] = weights["weight"] / (2 * len(two_stage_mapping))
    return weights


def calculate_two_frame_extended_comfort(
    score_df: pd.DataFrame, proposal_sampling: TrajectorySampling
) -> pd.DataFrame:
    """
    Calculates two-frame extended comfort by comparing only the overlapping parts of consecutive original frames.
    Handles varying observation intervals.

    :param score_df: DataFrame containing scores and states of frames.
    :param proposal_sampling: Sampling parameters for trajectory.
    :return: DataFrame containing two-frame extended comfort scores.
    """
    results = []
    interval_length = proposal_sampling.interval_length  # Default: 0.1s

    grouped_logs = score_df[score_df["frame_type"] == SceneFrameType.ORIGINAL].groupby(
        "log_name"
    )

    for log_name, group_df in grouped_logs:
        group_df = group_df.sort_values(by="start_time").reset_index(drop=True)

        for idx in range(len(group_df) - 1):  # Iterate over consecutive frames
            current_row = group_df.iloc[idx]
            next_row = group_df.iloc[idx + 1]

            observation_interval = (
                next_row["start_time"] - current_row["start_time"]
            )  # print(current_row["token"], next_row["token"], observation_interval)

            if abs(observation_interval) > 0.55:
                two_frame_comfort = np.nan
                next_token = np.nan
            else:
                overlap_start = int(observation_interval / interval_length)

                current_states = current_row["ego_simulated_states"]
                next_states = next_row["ego_simulated_states"]

                # Ensure they have the same shape
                assert (
                    current_states.shape == next_states.shape
                ), "Trajectories must be of equal length"

                # Extract only the overlapping part
                current_states_overlap = current_states[overlap_start:]
                next_states_overlap = next_states[:-overlap_start]

                # Define corresponding time points for overlap
                n_overlap = current_states_overlap.shape[
                    0
                ]  # Compute the actual number of overlapping steps
                time_point_s = (
                    np.arange(n_overlap) * interval_length
                )  # Generate aligned time steps

                # Compute two-frame extended comfort
                two_frame_comfort = ego_is_two_frame_extended_comfort(
                    current_states_overlap[None, :],
                    next_states_overlap[None, :],
                    time_point_s,
                )[0].astype(np.float64)

                next_token = next_row["token"]

            results.append(
                {
                    "current_token": current_row["token"],
                    "next_token": next_token,
                    "two_frame_extended_comfort": two_frame_comfort,
                }
            )

    return pd.DataFrame(results)


def compute_final_scores(pdm_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute final scores for each row in pdm_score_df after updating
    the weighted metrics with two-frame extended comfort.

    If 'two_frame_extended_comfort' is NaN for a row, the corresponding
    metric and its weight are set to zero, effectively ignoring it
    during normalization.

    :param pdm_score_df: DataFrame containing PDM scores and metrics.
    :return: A new DataFrame with the computed final scores.
    """
    pdm_score_df = pdm_score_df.copy()
    two_frame_scores = pdm_score_df["two_frame_extended_comfort"].to_numpy()

    weighted_metrics = np.stack(pdm_score_df["weighted_metrics"].to_numpy())
    weighted_metrics_array = np.stack(pdm_score_df["weighted_metrics_array"].to_numpy())

    for i, val in enumerate(two_frame_scores):
        if pd.isna(val):
            weighted_metrics[i, WeightedMetricIndex.TWO_FRAME_EXTENDEND_COMFORT] = 0
            weighted_metrics_array[
                i, WeightedMetricIndex.TWO_FRAME_EXTENDEND_COMFORT
            ] = 0
        else:
            weighted_metrics[i, WeightedMetricIndex.TWO_FRAME_EXTENDEND_COMFORT] = val

    weighted_metric_scores = (weighted_metrics * weighted_metrics_array).sum(axis=1)
    weighted_metric_scores /= weighted_metrics_array.sum(axis=1)

    final_scores = (
        pdm_score_df["multiplicative_metrics_prod"].to_numpy() * weighted_metric_scores
    )

    pdm_score_df["score"] = final_scores

    pdm_score_df.drop(
        columns=[
            "weighted_metrics",
            "weighted_metrics_array",
            "multiplicative_metrics_prod",
        ],
        inplace=True,
    )

    return pdm_score_df


def calculate_weighted_average_score(df: pd.DataFrame) -> pd.Series:
    """
    Calculate the weighted average score of a dataframe.
    :param df: Dataframe containing scores.
    """
    # Calculate weighted average of scores
    weights = df["weight"]
    weighted_scores = df[[c for c in df.columns if c != "weight"]].mul(weights, axis=0)
    weighted_scores_row = weighted_scores.sum()
    return weighted_scores_row


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """

    build_logger(cfg)
    worker = build_worker(cfg)

    metric_cache_tokens = set(metric_cache_refs(cfg.metric_cache_path, "v2"))
    if cfg.get("feature_cache_path"):
        # the split's tokens per log from the feature cache's index (no navsim logs needed)
        scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
        feature_cache = PackedCacheDataset(cfg.feature_cache_path, [], [], log_names=scene_filter.log_names)
        tokens_per_log: Dict[str, List[str]] = {}
        for log_name, token in zip(feature_cache.logs, feature_cache.tokens):
            if scene_filter.tokens is None or token in scene_filter.tokens:
                tokens_per_log.setdefault(log_name, []).append(token)
    else:
        # Extract scenes based on scene-loader to know which tokens to distribute across workers
        scene_loader = SceneLoader(
            sensor_blobs_path=None,
            data_path=Path(cfg.navsim_log_path),
            synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
            scene_filter=instantiate(cfg.train_test_split.scene_filter),
            sensor_config=SensorConfig.build_no_sensors(),
        )
        tokens_per_log = scene_loader.get_tokens_list_per_log()
    scene_tokens = {token for tokens in tokens_per_log.values() for token in tokens}

    tokens_to_evaluate = list(scene_tokens & metric_cache_tokens)
    num_missing_metric_cache_tokens = len(scene_tokens - metric_cache_tokens)
    num_unused_metric_cache_tokens = len(metric_cache_tokens - scene_tokens)
    if num_missing_metric_cache_tokens > 0:
        logger.warning(
            f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens."
        )
    if num_unused_metric_cache_tokens > 0:
        logger.warning(
            f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens."
        )
    logger.info("Starting pdm scoring of %s scenarios...", str(len(tokens_to_evaluate)))
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in tokens_per_log.items()
    ]
    score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.concat(score_rows)

    # Calculate two-frame extended comfort
    two_frame_comfort_df = calculate_two_frame_extended_comfort(
        pdm_score_df, proposal_sampling=instantiate(cfg.simulator.proposal_sampling)
    )

    # Merge two-frame comfort scores and drop unnecessary columns in one step
    pdm_score_df = (
        pdm_score_df.drop(
            columns=["ego_simulated_states"]
        )  # Remove the unwanted column first
        .merge(
            two_frame_comfort_df[["current_token", "two_frame_extended_comfort"]],
            left_on="token",
            right_on="current_token",
            how="left",
        )
        .drop(columns=["current_token"])  # Remove merged key after the merge
    )

    # Compute final scores
    pdm_score_df = compute_final_scores(pdm_score_df)

    try:
        if hasattr(cfg.train_test_split, "two_stage_mapping"):
            two_stage_mapping: Dict[str, List[str]] = dict(
                cfg.train_test_split.two_stage_mapping
            )
        else:
            # infer two stage mapping from results
            two_stage_mapping = infer_two_stage_mapping(
                pdm_score_df, first_stage_duration=4.0
            )
        validate_two_stage_mapping(pdm_score_df, two_stage_mapping)

        # calculate weights for pseudo closed loop using config
        weights = calculate_pseudo_closed_loop_weights(
            pdm_score_df, two_stage_mapping=two_stage_mapping
        )
        assert len(weights) == len(
            pdm_score_df
        ), "Couldn't calculate weights for all tokens."
        pdm_score_df = pdm_score_df.merge(weights, on="token")
        pseudo_closed_loop_valid = True
    except Exception:
        logger.warning("----------- Failed to calculate pseudo closed-loop weights:")
        traceback.print_exc()
        pdm_score_df["weight"] = 1.0
        pseudo_closed_loop_valid = False

    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    if num_failed_scenarios > 0:
        failed_tokens = pdm_score_df[not pdm_score_df["valid"]]["token"].to_list()
    else:
        failed_tokens = []

    score_cols = [
        c
        for c in pdm_score_df.columns
        if (
            (
                any(score.name in c for score in fields(PDMResults))
                or c == "two_frame_extended_comfort"
                or c == "score"
                or c == "diversity"
            )
            and c != "pdm_score"
        )
    ]

    # Calculate average score
    average_row = pdm_score_df[score_cols].mean(skipna=True)
    average_row["token"] = "average_all_frames"
    average_row["valid"] = pdm_score_df["valid"].all()

    # Calculate pseudo closed loop score with weighted average
    pseudo_closed_loop_row = calculate_weighted_average_score(
        pdm_score_df[score_cols + ["weight"]]
    )
    pseudo_closed_loop_row["token"] = "pseudo_closed_loop"
    pseudo_closed_loop_row["valid"] = pseudo_closed_loop_valid

    # Original frames average
    original_frames = pdm_score_df[
        pdm_score_df["frame_type"] == SceneFrameType.ORIGINAL
    ]
    average_original_row = original_frames[score_cols].mean(skipna=True)
    average_original_row["token"] = "average_expert_frames"
    average_original_row["valid"] = original_frames["valid"].all()

    # append average and pseudo closed loop scores
    pdm_score_df = pdm_score_df[["token", "valid"] + score_cols]
    pdm_score_df.loc[len(pdm_score_df)] = average_row
    pdm_score_df.loc[len(pdm_score_df)] = pseudo_closed_loop_row
    pdm_score_df.loc[len(pdm_score_df)] = average_original_row

    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {pdm_score_df['score'].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    )

    if cfg.verbose:
        logger.info(
            f"""
            Detailed results:
            {pdm_score_df.iloc[-3:].T}
            """
        )
    if num_failed_scenarios > 0:
        logger.info(
            f"""
            List of failed tokens:
            {failed_tokens}
            """
        )


if __name__ == "__main__":
    main()
