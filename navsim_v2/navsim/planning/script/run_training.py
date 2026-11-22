import os

# One Triton cache per DDP rank: Triton 2.1 writes cache groups non-atomically, so two ranks compiling the same kernel
# (the scorer's kernels at the first step) can read each other's half-written group
if "LOCAL_RANK" in os.environ:
    os.environ["TRITON_CACHE_DIR"] = os.path.join(os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache")),
                                                  f"rank{os.environ['LOCAL_RANK']}")
import random
from typing import Tuple
from pathlib import Path
import logging
from functools import partial

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.loggers.wandb import WandbLogger

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.callbacks import MetricsBar, StepRateCallback
from navsim.planning.training.ema import EMACallback
from navsim.planning.training.packed_cache import PackedCacheDataset

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,

        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,

        synthetic_scenes_path=Path(cfg.synthetic_scenes_path),
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")
    # launch record: the hydra overrides are in code/hydra, the env knobs are not
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "launch.txt"), "w") as f:
        import subprocess, sys
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
        f.write(f"git {head}\n" + "".join(f"{k}={os.environ[k]}\n" for k in sorted(os.environ)
                if k.startswith(("NAVSIM_", "CUDA_VISIBLE", "WANDB_MODE", "SLURM_JOB"))))
        f.write("python " + " ".join(sys.argv) + "\n")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        if cfg.get("cache_format", "dir") == "packed":
            # u8_images: images stay uint8 through the loader and pinned copy, divided by 255 on the GPU
            cache_dataset = partial(PackedCacheDataset, u8_images=cfg.get("packed_u8_images", False))
        else:
            cache_dataset = CacheOnlyDataset
        train_data = cache_dataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = cache_dataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    logger.info("Building Datasets")
    # persistent workers: no worker restart (and dataset re-open) at every epoch and validation round
    loader_params = dict(cfg.dataloader.params)
    loader_params.setdefault("persistent_workers", loader_params.get("num_workers", 0) > 0)
    train_dataloader = DataLoader(train_data, **loader_params, shuffle=True, drop_last=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **loader_params, shuffle=False, drop_last=True)
    logger.info("Num validation samples: %d", len(val_data))

    logger.info("Building swanlab logger")
    log_config = {
        "agent": OmegaConf.to_container(cfg.agent, resolve=True),
        "trainer": OmegaConf.to_container(cfg.trainer, resolve=True),
    }
    if os.getenv("WANDB_MODE") == "disabled":
        train_logger = CSVLogger(save_dir=cfg.output_dir, name="csv")
    else:
        train_logger = WandbLogger(name=cfg.experiment_name, save_dir=cfg.output_dir + "/wandb", project="navsim_v2")
    train_logger.log_hyperparams(log_config)

    checkpoint_kwargs = {}
    if "checkpoint" in cfg.trainer and cfg.trainer.checkpoint is not None:
        checkpoint_kwargs = OmegaConf.to_container(cfg.trainer.checkpoint, resolve=True)

    checkpoint_cb = ModelCheckpoint(
        dirpath=cfg.output_dir + "/checkpoints/",
        **checkpoint_kwargs,
    )
    # last.ckpt every epoch: the resume point (RESUME_CKPT). Not save_last=True: in Lightning 2.x that only copies a
    # checkpoint the callback saves, i.e. a new best
    last_cb = ModelCheckpoint(dirpath=cfg.output_dir + "/checkpoints/", filename="last", monitor=None, save_top_k=1,
                              enable_version_counter=False)

    callbacks = [checkpoint_cb, last_cb] + agent.get_training_callbacks()
    if cfg.get("ema_decay", 0) > 0:  # EMA weights: validated and stored as the checkpoints' state_dict (ema.py)
        callbacks.append(EMACallback(cfg.ema_decay))
    callbacks += [MetricsBar(), StepRateCallback()]

    logger.info("Building Trainer")
    trainer = pl.Trainer(**cfg.trainer.params, logger=train_logger, callbacks=callbacks)

    logger.info("Starting Training")
    # RESUME_CKPT=<run>/checkpoints/last.ckpt continues a run (optimizer, epoch, EMA) after a wall-time limit
    resume = os.environ.get("RESUME_CKPT") or None
    if resume:
        logger.info(f"Resuming from {resume}")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=resume,
    )


if __name__ == "__main__":
    main()
