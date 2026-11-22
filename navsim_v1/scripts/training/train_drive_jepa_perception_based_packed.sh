#!/bin/bash
# Faster training: packed feature cache, training scores on the GPU, EMA weights.
# Needs $NAVSIM_EXP_ROOT/navtrain_drive_jepa_vit_packed and $NAVSIM_EXP_ROOT/train_metric_cache_v1_gpu
# (https://huggingface.co/datasets/LinhanWang/Drive-JEPA-packed).
# agent.config.vit_activation_checkpointing=false is faster but needs ~31 GB per GPU at batch size 32.

export NAVSIM_DEVKIT_ROOT=$(pwd)
# use navsim_v1 code even if navsim_v2 is pip-installed in the env
export PYTHONPATH=$NAVSIM_DEVKIT_ROOT:$PYTHONPATH
TRAIN_TEST_SPLIT=navtrain

torchrun --standalone --nproc_per_node=gpu $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=drive_jepa_perception_based_agent \
        ++agent.config.gpu_score=true \
        ++agent.config.num_pseudo_targets=2 \
        ++agent.config.proposal_num=64 \
        dataloader.params.batch_size=32 \
        dataloader.params.num_workers=8 \
        experiment_name=train_drive_jepa_perception_based_agent_packed \
        train_test_split=$TRAIN_TEST_SPLIT \
        trainer.params.max_epochs=20 \
        trainer.params.strategy=ddp \
        cache_path="${NAVSIM_EXP_ROOT}/navtrain_drive_jepa_vit_packed" \
        cache_format=packed \
        packed_u8_images=true \
        ema_decay=0.9999 \
        "$@"
