"""
PDM-score evaluation in two stages, instead of run_pdm_score.py's per-scene inference from the sensor blobs inside
each scoring worker:
  1. inference: batched forward passes over a packed feature cache of the split (run_dataset_caching.py
     cache_format=packed), trajectories written as a submission pickle (<output_dir>/trajectories.pkl, the
     run_pdm_score_from_submission.py format)
  2. scoring: pdm_score of each token in a process pool (cfg.worker); the CSV is laid out as run_pdm_score.py's
Set trajectory_file to skip stage 1 and score an existing pickle.
diversity=true: also the proposal diversity D of each token (navsim.evaluate.diversity, as navsim_v2's
run_pdm_score_diversity.py) from the final-layer proposals, computed in the scoring workers; a `diversity` column in the CSV.

    python navsim/planning/script/run_pdm_score_batched.py train_test_split=navtest \
        agent=drive_jepa_perception_based_agent agent.checkpoint_path=<ckpt> \
        cache_path=$NAVSIM_EXP_ROOT/navtest_drive_jepa_vit_packed experiment_name=eval_batched \
        worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=32
"""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import logging
import pickle
import time
import traceback

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.diversity import miou_diversity_from_proposals
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.training.packed_cache import INDEX_NAME, PackedCacheDataset, load_metric_cache, metric_cache_refs

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score_batched"


def infer_trajectories(
    cfg: DictConfig, tokens: List[str], keep_proposals: bool = False
) -> Tuple[Dict[str, Trajectory], Dict[str, np.ndarray]]:
    """Agent trajectories of the tokens from batched forward passes over the packed feature cache (fp32, eval mode,
    as AbstractAgent.compute_trajectory); with keep_proposals also the final-layer proposals (N, T, 3) per token."""
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    agent = agent.cuda().eval()
    # modules whose batched output otherwise depends on the other samples of the batch (Drive-JEPA's
    # TemporalSelfAttention): per-sample semantics, as the per-scene (batch 1) inference of run_pdm_score.py
    for module in agent.modules():
        if hasattr(module, "per_sample_query"):
            module.per_sample_query = True

    dataset = PackedCacheDataset(cfg.cache_path, agent.get_feature_builders(), [], u8_images=cfg.u8_images)
    wanted = set(tokens)
    rows = [i for i, token in enumerate(dataset.tokens) if token in wanted]
    missing = wanted - {dataset.tokens[i] for i in rows}
    assert not missing, f"{len(missing)} tokens missing from the feature cache {cfg.cache_path}"
    loader = DataLoader(
        torch.utils.data.Subset(dataset, rows),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=True,
        shuffle=False,
    )

    trajectories: Dict[str, Trajectory] = {}
    proposals: Dict[str, np.ndarray] = {}
    row_iter = iter(rows)
    with torch.no_grad():
        for features, _ in loader:
            features = {k: v.cuda(non_blocking=True) for k, v in features.items()}
            out = agent.forward(features)
            poses = out["trajectory"].cpu().numpy()
            batch_proposals = out["proposals"].cpu().numpy() if keep_proposals else [None] * len(poses)
            for pose, props in zip(poses, batch_proposals):
                token = dataset.tokens[next(row_iter)]
                trajectories[token] = Trajectory(pose)
                if keep_proposals:
                    proposals[token] = props
    return trajectories, proposals


def score_tokens(args: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """pdm_score rows of a chunk of tokens (one worker_map call)."""
    cfg: DictConfig = args[0]["cfg"]
    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    rows = []
    for a in args:
        row: Dict[str, Any] = {"token": a["token"], "valid": True}
        try:
            result = pdm_score(
                metric_cache=load_metric_cache(a["metric_cache_path"]),
                model_trajectory=a["trajectory"],
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            row.update(asdict(result))
            if a.get("proposals") is not None:
                row["diversity"] = miou_diversity_from_proposals(a["proposals"])["diversity_mean"]
        except Exception:
            logger.warning(f"----------- Scoring failed for token {a['token']}:")
            traceback.print_exc()
            row["valid"] = False
        rows.append(row)
    return rows


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    build_logger(cfg)
    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # per-sample directory cache or packed root (pack_metric_cache.py)
    metric_cache_paths = metric_cache_refs(cfg.metric_cache_path, "v1")
    # as run_pdm_score.py: the scenes of the split's scene filter that have a metric cache; the feature cache was built
    # from the same scene filter, so its index lists the scenes
    scene_tokens = [str(t) for t in np.load(Path(cfg.cache_path) / INDEX_NAME)["tokens"]]
    tokens = sorted(set(scene_tokens) & set(metric_cache_paths))
    logger.info(f"{len(tokens)} tokens to evaluate ({len(scene_tokens)} scenes in the feature cache, "
                f"{len(metric_cache_paths)} in the metric cache)")

    t0 = time.time()
    diversity = cfg.get("diversity", False)
    proposals: Dict[str, np.ndarray] = {}
    if cfg.trajectory_file is None:
        trajectories, proposals = infer_trajectories(cfg, tokens, keep_proposals=diversity)
        trajectory_file = save_path / "trajectories.pkl"
        with open(trajectory_file, "wb") as f:
            pickle.dump({"predictions": [trajectories]}, f)
        logger.info(f"Inference of {len(trajectories)} tokens in {time.time() - t0:.0f} s -> {trajectory_file}")
    else:
        assert not diversity, "diversity needs the proposals of an inference run (trajectory_file=null)"
        with open(cfg.trajectory_file, "rb") as f:
            trajectories = pickle.load(f)["predictions"][0]
    missing = set(tokens) - set(trajectories)
    assert not missing, f"no trajectory for {len(missing)} tokens"

    t1 = time.time()
    worker = build_worker(cfg)
    data_points = [
        {"cfg": cfg, "token": t, "metric_cache_path": metric_cache_paths[t], "trajectory": trajectories[t],
         "proposals": proposals.get(t)}
        for t in tokens
    ]
    score_rows = worker_map(worker, score_tokens, data_points)
    logger.info(f"Scoring of {len(score_rows)} tokens in {time.time() - t1:.0f} s")

    pdm_score_df = pd.DataFrame(score_rows)
    num_successful = pdm_score_df["valid"].sum()
    average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")
    logger.info(
        f"""
        Finished running evaluation in {time.time() - t0:.0f} s.
            Number of successful scenarios: {num_successful}.
            Number of failed scenarios: {len(pdm_score_df) - 1 - num_successful}.
            Final average score of valid results: {pdm_score_df['score'].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    )


if __name__ == "__main__":
    main()
