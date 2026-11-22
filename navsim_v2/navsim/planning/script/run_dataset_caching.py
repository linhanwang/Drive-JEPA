from typing import Any, Dict, List, Optional, Union
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ctypes
import gc
import json
import logging
import multiprocessing
import uuid
import os
import time

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import pytorch_lightning as pl

from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.utils.multithreading.worker_utils import worker_map

from navsim.planning.training.dataset import Dataset
from navsim.common.dataloader import SceneLoader
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.packed_cache import INDEX_NAME, SHARD_NAME, SampleEncoder, make_fields, write_index

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def tokens_per_log(scene_filter: SceneFilter, data_path: Path, sensor_blobs_path: Path) -> Dict[str, List[str]]:
    """Scene tokens of each log passing the filter (main() runs this in a spawned process, see there)."""
    scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,

        synthetic_scenes_path=None,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    return scene_loader.get_tokens_list_per_log()


def instantiate_for_caching(agent_cfg: DictConfig) -> AbstractAgent:
    """The agent, without its model and training state if it supports cache_data."""
    return instantiate(agent_cfg, **({"cache_data": True} if "cache_data" in agent_cfg else {}))


def cache_features(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Optional[Any]]:
    """
    Helper function to cache features and targets of learnable agent.
    :param args: arguments for caching
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]

    agent: AbstractAgent = instantiate_for_caching(cfg.agent)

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
    logger.info(f"Extracted {len(scene_loader.tokens)} scenarios for thread_id={thread_id}, node_id={node_id}.")

    dataset = Dataset(
        scene_loader=scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )
    return []


def cache_features_packed(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    """
    Packed-cache counterpart of cache_features: computes the samples of a chunk of logs and appends them to one
    shard file (<cache_path>/tmp/<uuid>.bin); main() renames the shards and writes index.npz.
    :param args: arguments for caching
    :return: [shard path, field schema, rows (log, token, offset, length, small field values)]
    """
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    log_names = [a["log_file"] for a in args]
    cfg: DictConfig = args[0]["cfg"]

    agent: AbstractAgent = instantiate_for_caching(cfg.agent)
    feature_builders, target_builders = agent.get_feature_builders(), agent.get_target_builders()

    def scenes():
        # one SceneLoader per log: a loader keeps its logs unpickled in memory (navtrain: 14 GB of pickles in total,
        # several times that unpickled), so loading a worker's whole chunk at once runs 32 workers out of memory
        for a in args:
            scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
            scene_filter.log_names = [a["log_file"]]
            scene_filter.tokens = a["tokens"]
            scene_loader = SceneLoader(
                sensor_blobs_path=Path(cfg.sensor_blobs_path),
                data_path=Path(cfg.navsim_log_path),

                synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
                scene_filter=scene_filter,
                sensor_config=agent.get_sensor_config(),
            )
            for token in scene_loader.tokens:
                yield scene_loader.get_scene_from_token(token)
            del scene_loader
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)  # return the log's freed heap to the OS (fragmentation)

    tmp_dir = Path(cfg.cache_path) / "tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    shard_path = tmp_dir / f"{uuid.uuid4()}.bin"
    encoder, rows, pos = None, [], 0
    with open(shard_path, "wb") as f:
        for scene in scenes():
            agent_input = scene.get_agent_input()
            sample = []
            for builder in feature_builders:
                sample += [(builder.get_unique_name(), k, v) for k, v in builder.compute_features(agent_input).items()]
            for builder in target_builders:
                sample += [(builder.get_unique_name(), k, v) for k, v in builder.compute_targets(scene).items()]
            if encoder is None:
                encoder = SampleEncoder(make_fields(sample, allow_u8=cfg.get("packed_u8", True)))
            metadata = scene.scene_metadata
            frame, small = encoder(sample, f"{metadata.log_name}/{metadata.initial_token}")
            f.write(frame)
            rows.append((metadata.log_name, metadata.initial_token, pos, len(frame), small))
            pos += len(frame)
    logger.info(f"Cached {len(rows)} samples of {len(log_names)} logs into {shard_path}")
    return [dict(path=str(shard_path), fields=encoder.fields if encoder else None, rows=rows)]


def finish_packed(cache_path: Path, chunks: List[Dict[str, Any]]) -> None:
    """Renames the chunks' shards to data_XXX.bin and writes index.npz (rows sorted by log, token)."""
    chunks = sorted((c for c in chunks if c["rows"]), key=lambda c: (c["rows"][0][0], c["rows"][0][1]))
    fields = chunks[0]["fields"]
    assert all(c["fields"] == fields for c in chunks), "chunks disagree on the field schema"
    rows = []
    for shard, chunk in enumerate(chunks):
        os.rename(chunk["path"], cache_path / SHARD_NAME.format(shard))
        rows += [(log, token, shard, offset, length, small) for log, token, offset, length, small in chunk["rows"]]
    rows.sort(key=lambda r: (r[0], r[1]))
    assert len({r[1] for r in rows}) == len(rows), "duplicate tokens"
    write_index(cache_path, fields, *zip(*rows))
    os.rmdir(cache_path / "tmp")
    logger.info(f"Packed cache {cache_path}: {len(rows)} samples, {len(chunks)} shards, "
                f"{sum(r[4] for r in rows) / 1e9:.1f} GB in shards")
    for f in fields:
        logger.info(f"  field {f}")


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for dataset caching script.
    :param cfg: omegaconf dictionary
    """
    logger.info("Global Seed set to 0")
    pl.seed_everything(0, workers=True)

    logger.info("Building Worker")
    worker: WorkerPool = instantiate(cfg.worker)

    logger.info("Building SceneLoader")
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    # in a spawned process: a SceneLoader of all logs takes ~10 GB here (navtrain), which the forked workers would
    # inherit and, through refcounts and gc, gradually copy (32 workers -> out of memory)
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as executor:
        log_tokens = executor.submit(
            tokens_per_log, scene_filter, Path(cfg.navsim_log_path), Path(cfg.sensor_blobs_path)
        ).result()
    n_scenes = sum(len(tokens) for tokens in log_tokens.values())
    logger.info(f"Extracted {n_scenes} scenarios for training/validation dataset")

    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in log_tokens.items()
    ]

    if cfg.get("cache_format", "dir") == "packed":
        cache_path = Path(cfg.cache_path)
        assert not (cache_path / INDEX_NAME).exists(), f"{cache_path} is already a packed cache"
        assert not (cache_path / "tmp").exists(), f"{cache_path / 'tmp'} left over from an unfinished run"
        t0 = time.time()
        chunks = worker_map(worker, cache_features_packed, data_points)
        finish_packed(cache_path, chunks)
        with open(cache_path / "packed.json", "w") as f:
            json.dump({"agent": cfg.agent._target_, "navsim_log_path": cfg.navsim_log_path,
                       "samples": n_scenes, "seconds": round(time.time() - t0)}, f, indent=2)
    else:
        _ = worker_map(worker, cache_features, data_points)
    logger.info(f"Finished caching {n_scenes} scenarios for training/validation dataset")


if __name__ == "__main__":
    main()
